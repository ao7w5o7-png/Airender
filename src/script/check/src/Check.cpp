#include "air/script/Check.h"

#include "air/core/Json.h"

#include <Luau/Ast.h>
#include <Luau/BuiltinDefinitions.h>
#include <Luau/Common.h>
#include <Luau/ConfigResolver.h>
#include <Luau/Error.h>
#include <Luau/FileResolver.h>
#include <Luau/Frontend.h>
#include <Luau/Module.h>
#include <Luau/ToString.h>
#include <Luau/Type.h>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <format>
#include <map>
#include <set>
#include <tuple>

namespace air::script
{

namespace
{

// The name of the definitions in findings: what `aircli script types` writes.
constexpr std::string_view kDefinitions = "air.d.luau";

bool IsData(std::string_view name)
{
    return name.ends_with(".json");
}

// ---------------------------------------------------------------------------
// Data files
// ---------------------------------------------------------------------------

std::string Quoted(std::string_view text)
{
    std::string out = "\"";
    for (const char c : text)
    {
        if (c == '"' || c == '\\')
        {
            out += '\\';
            out += c;
        }
        else if (u8(c) < 0x20)
        {
            out += std::format("\\{:03}", u8(c));
        }
        else
        {
            out += c;
        }
    }
    return out + '"';
}

// The Luau type of all of these values: what the elements of a list have between them. A field some of them lack is
// optional.
std::string TypeOf(const std::vector<const json::Value*>& values)
{
    std::set<std::string> kinds;
    std::vector<const json::Value*> objects;
    std::vector<const json::Value*> elements;
    bool arrays = false;
    for (const json::Value* value : values)
    {
        if (value->IsObject())
        {
            objects.push_back(value);
        }
        else if (value->IsArray())
        {
            arrays = true;
            for (const json::Value& element : value->AsArray())
            {
                elements.push_back(&element);
            }
        }
        else
        {
            kinds.insert(value->IsNumber()   ? "number"
                         : value->IsString() ? "string"
                         : value->IsBool()   ? "boolean"
                                             : "nil");
        }
    }
    if (arrays)
    {
        kinds.insert("{ " + (elements.empty() ? std::string("any") : TypeOf(elements)) + " }");
    }
    if (!objects.empty())
    {
        std::map<std::string, std::vector<const json::Value*>> fields;
        for (const json::Value* object : objects)
        {
            for (const auto& [name, field] : object->AsObject())
            {
                fields[name].push_back(&field);
            }
        }
        std::string table;
        for (const auto& [name, of] : fields)
        {
            std::string type = TypeOf(of);
            if (of.size() < objects.size() && type != "nil")
            {
                type = std::format("({})?", type);
            }
            table += std::format("{}[{}]: {}", table.empty() ? "" : ", ", Quoted(name), type);
        }
        kinds.insert("{ " + table + " }");
    }
    std::string type;
    for (const std::string& kind : kinds)
    {
        type += (type.empty() ? "" : " | ") + kind;
    }
    return type;
}

// The script a data file stands for.
std::string DataModule(const json::Value& data)
{
    return std::format("--!strict\nreturn (nil :: any) :: {}\n", TypeOf({&data}));
}

// ---------------------------------------------------------------------------
// The files
// ---------------------------------------------------------------------------

struct Files
{
    const Source& scripts;
    const Source& library;
    std::set<std::string, std::less<>> names; // of both

    const Source& Of(std::string_view name) const { return name.starts_with("@air/") ? library : scripts; }
    std::string PathOf(const std::string& name) const { return Of(name).PathOf(name); }
};

class Resolver final : public Luau::FileResolver
{
public:
    explicit Resolver(const Files& files) : mFiles(files) {}

    std::optional<Luau::SourceCode> readSource(const Luau::ModuleName& name) override
    {
        if (!mFiles.names.contains(name))
        {
            return std::nullopt;
        }
        std::optional<std::string> text = mFiles.Of(name).Read(name);
        if (!text)
        {
            return std::nullopt;
        }
        if (IsData(name))
        {
            const std::optional<json::Value> data = json::Parse(*text);
            text = data ? DataModule(*data) : "return nil :: any\n"; // the mistake in it is reported on its own
        }
        return Luau::SourceCode{std::move(*text), Luau::SourceCode::Module};
    }

    std::optional<Luau::ModuleInfo> resolveModule(const Luau::ModuleInfo* context, Luau::AstExpr* node,
                                                  const Luau::TypeCheckLimits&) override
    {
        const auto* request = node->as<Luau::AstExprConstantString>();
        if (!context || !request)
        {
            return std::nullopt;
        }
        std::string error;
        std::string name = ResolveModule(context->name, {request->value.data, request->value.size}, error);
        return mFiles.names.contains(name) ? std::optional(Luau::ModuleInfo{std::move(name)}) : std::nullopt;
    }

    std::string getHumanReadableModuleName(const Luau::ModuleName& name) const override { return mFiles.PathOf(name); }

private:
    const Files& mFiles;
};

// ---------------------------------------------------------------------------
// What the checker knows nothing of by itself
// ---------------------------------------------------------------------------

// The fields a value of this type can have. False: any, as far as the type says.
bool FieldsOf(Luau::TypeId type, std::set<std::string, std::less<>>& fields, u32 depth = 0)
{
    type = Luau::follow(type);
    if (depth > 8)
    {
        return false;
    }
    if (const auto* table = Luau::get<Luau::TableType>(type))
    {
        if (table->indexer || table->state != Luau::TableState::Sealed)
        {
            return false;
        }
        for (const auto& [name, property] : table->props)
        {
            fields.insert(name);
        }
        return true;
    }
    if (const auto* either = Luau::get<Luau::UnionType>(type))
    {
        // An optional table, or one of several; what is no table takes no fields.
        return std::all_of(either->options.begin(), either->options.end(),
                           [&](Luau::TypeId option)
                           {
                               option = Luau::follow(option);
                               return Luau::get<Luau::PrimitiveType>(option) ||
                                      Luau::get<Luau::SingletonType>(option) || FieldsOf(option, fields, depth + 1);
                           });
    }
    if (const auto* both = Luau::get<Luau::IntersectionType>(type))
    {
        return std::all_of(both->parts.begin(), both->parts.end(),
                           [&](Luau::TypeId part) { return FieldsOf(part, fields, depth + 1); });
    }
    return false;
}

// Whether a constant can stand where this type is expected; true where the type leaves it open.
bool Takes(Luau::TypeId type, const Luau::AstExpr& constant, u32 depth = 0)
{
    type = Luau::follow(type);
    const auto* text = constant.as<Luau::AstExprConstantString>();
    const auto* flag = constant.as<Luau::AstExprConstantBool>();
    if (depth > 8)
    {
        return true;
    }
    if (const auto* primitive = Luau::get<Luau::PrimitiveType>(type))
    {
        return primitive->type == (text                                         ? Luau::PrimitiveType::String
                                   : flag                                       ? Luau::PrimitiveType::Boolean
                                   : constant.is<Luau::AstExprConstantNumber>() ? Luau::PrimitiveType::Number
                                                                                : Luau::PrimitiveType::NilType);
    }
    if (const auto* single = Luau::get<Luau::SingletonType>(type))
    {
        const auto* name = Luau::get<Luau::StringSingleton>(single);
        const auto* value = Luau::get<Luau::BooleanSingleton>(single);
        return (name && text && name->value == std::string_view(text->value.data, text->value.size)) ||
               (value && flag && value->value == flag->value);
    }
    const auto takes = [&](Luau::TypeId part) { return Takes(part, constant, depth + 1); };
    if (const auto* either = Luau::get<Luau::UnionType>(type))
    {
        return std::any_of(either->options.begin(), either->options.end(), takes);
    }
    if (const auto* both = Luau::get<Luau::IntersectionType>(type))
    {
        return std::all_of(both->parts.begin(), both->parts.end(), takes);
    }
    return !Luau::get<Luau::TableType>(type) && !Luau::get<Luau::FunctionType>(type) &&
           !Luau::get<Luau::ExternType>(type);
}

class Walk final : public Luau::AstVisitor
{
public:
    // `module`: the types of a strict file, or null. `constants` takes what the checker mostly finds by itself.
    Walk(const Files& files, const std::string& file, const Luau::Module* module, std::vector<Finding>& findings,
         std::vector<Finding>& constants, std::set<std::pair<std::string, u32>>& requireLines)
        : mFiles(files), mFile(file), mModule(module), mFindings(findings), mConstants(constants),
          mRequireLines(requireLines), mKeepsState(!file.ends_with(".test.luau"))
    {
    }

    // The checker does not look into the tables of an optional map (`models: { [string]: Model }?`), though it knows
    // what is expected there.
    bool visit(Luau::AstExprConstantString* text) override { return Constant(*text); }
    bool visit(Luau::AstExprConstantNumber* number) override { return Constant(*number); }
    bool visit(Luau::AstExprConstantBool* flag) override { return Constant(*flag); }

    // The language lets a table have fields its type does not know, so that a misspelt optional one goes unnoticed. In
    // a table that is written where its type is known it can only be a mistake.
    bool visit(Luau::AstExprTable* table) override
    {
        const Luau::TypeId* expected = mModule ? mModule->astExpectedTypes.find(table) : nullptr;
        std::set<std::string, std::less<>> fields;
        if (!expected || !FieldsOf(*expected, fields) || fields.empty())
        {
            return true;
        }
        for (const Luau::AstExprTable::Item& item : table->items)
        {
            const auto* key = item.key ? item.key->as<Luau::AstExprConstantString>() : nullptr;
            const std::string_view name = key ? std::string_view(key->value.data, key->value.size) : std::string_view();
            if (key && !fields.contains(name))
            {
                std::string known;
                for (const std::string& field : fields)
                {
                    known += (known.empty() ? "" : ", ") + field;
                }
                Add(key->location,
                    std::format("there is no field `{}` here: {} has {}", name, NameOf(*expected), known), true);
            }
        }
        return true;
    }

    bool visit(Luau::AstExprFunction* function) override
    {
        ++mDepth;
        function->body->visit(this);
        --mDepth;
        return false;
    }

    bool visit(Luau::AstStatLocal* statement) override
    {
        for (size_t i = 0; i < statement->vars.size && i < statement->values.size; ++i)
        {
            const auto* call = statement->values.data[i]->as<Luau::AstExprCall>();
            const auto* global = call ? call->func->as<Luau::AstExprGlobal>() : nullptr;
            const auto* request = global && global->name == "require" && call->args.size > 0
                                      ? call->args.data[0]->as<Luau::AstExprConstantString>()
                                      : nullptr;
            if (request && IsData({request->value.data, request->value.size}))
            {
                mData.insert(statement->vars.data[i]);
            }
        }
        return true;
    }

    bool visit(Luau::AstStatAssign* assign) override
    {
        for (Luau::AstExpr* target : assign->vars)
        {
            Write(target, true);
        }
        return true;
    }

    bool visit(Luau::AstStatCompoundAssign* assign) override
    {
        Write(assign->var, true);
        return true;
    }

    bool visit(Luau::AstStatFunction* function) override
    {
        Write(function->name, true);
        return true;
    }

    bool visit(Luau::AstExprCall* call) override
    {
        if (const auto* global = call->func->as<Luau::AstExprGlobal>(); global && global->name == "require")
        {
            Require(*call);
        }
        else if (const auto* member = call->func->as<Luau::AstExprIndexName>(); member && call->args.size > 0)
        {
            const auto* library = member->expr->as<Luau::AstExprGlobal>();
            if (library && library->name == "table")
            {
                const std::string_view name = member->index.value;
                if (name == "insert" || name == "remove" || name == "clear" || name == "sort")
                {
                    Write(call->args.data[0], false);
                }
                else if (name == "move")
                {
                    Write(call->args.data[call->args.size > 4 ? 4 : 0], false);
                }
            }
        }
        else if (const auto* raw = call->func->as<Luau::AstExprGlobal>();
                 raw && raw->name == "rawset" && call->args.size > 0)
        {
            Write(call->args.data[0], false);
        }
        return true;
    }

private:
    bool Constant(const Luau::AstExpr& constant)
    {
        const Luau::TypeId* expected = mModule ? mModule->astExpectedTypes.find(&constant) : nullptr;
        if (expected && !Takes(*expected, constant))
        {
            const auto* text = constant.as<Luau::AstExprConstantString>();
            mConstants.push_back({mFiles.PathOf(mFile), constant.location.begin.line + 1,
                                  constant.location.begin.column + 1,
                                  std::format("expected {}, got {}", NameOf(*expected),
                                              text ? Quoted({text->value.data, text->value.size})
                                              : constant.is<Luau::AstExprConstantNumber>() ? "a number"
                                                                                           : "a boolean"),
                                  true});
        }
        return true;
    }

    static std::string NameOf(Luau::TypeId type)
    {
        Luau::ToStringOptions options;
        options.maxTableLength = 1; // the name of a type that has one, else not all of it
        return Luau::toString(type, options);
    }

    void Add(const Luau::Location& location, std::string message, bool error)
    {
        mFindings.push_back(
            {mFiles.PathOf(mFile), location.begin.line + 1, location.begin.column + 1, std::move(message), error});
    }

    // `assigned`: the target itself takes a value; else what it holds is changed.
    void Write(Luau::AstExpr* target, bool assigned)
    {
        bool whole = assigned;
        while (true)
        {
            if (auto* name = target->as<Luau::AstExprIndexName>())
            {
                target = name->expr;
            }
            else if (auto* index = target->as<Luau::AstExprIndexExpr>())
            {
                target = index->expr;
            }
            else if (auto* group = target->as<Luau::AstExprGroup>())
            {
                target = group->expr;
            }
            else if (auto* cast = target->as<Luau::AstExprTypeAssertion>())
            {
                target = cast->expr;
                continue;
            }
            else
            {
                break;
            }
            whole = false;
        }
        if (const auto* global = target->as<Luau::AstExprGlobal>(); global && whole)
        {
            Add(global->location,
                std::format("globals are read-only when the script runs: declare `{}` with local", global->name.value),
                true);
        }
        const auto* local = target->as<Luau::AstExprLocal>();
        if (local && !whole && mData.contains(local->local))
        {
            Add(local->location, std::format("`{}` is a data file's table: read-only", local->local->name.value), true);
        }
        else if (local && local->local->functionDepth == 0 && mDepth > 0 && mKeepsState)
        {
            Add(local->location,
                std::format("module state: `{}` is lost at a hot reload; keep it in world.state",
                            local->local->name.value),
                false);
        }
    }

    void Require(const Luau::AstExprCall& call)
    {
        const auto* request = call.args.size > 0 ? call.args.data[0]->as<Luau::AstExprConstantString>() : nullptr;
        if (!request)
        {
            return;
        }
        std::string error;
        const std::string name = ResolveModule(mFile, {request->value.data, request->value.size}, error);
        if (error.empty() && mFiles.names.contains(name))
        {
            return;
        }
        if (error.empty())
        {
            error = std::format("there is no file {}", name);
            const auto same = [&](const std::string& other) {
                return std::ranges::equal(other, name,
                                          [](char a, char b) { return std::tolower(u8(a)) == std::tolower(u8(b)); });
            };
            const auto other = std::find_if(mFiles.names.begin(), mFiles.names.end(), same);
            if (other != mFiles.names.end())
            {
                error += std::format(" (there is {}: names are exact in case)", *other);
            }
        }
        Add(request->location, "require: " + error, true);
        mRequireLines.insert({mFiles.PathOf(mFile), call.location.begin.line + 1});
    }

    const Files& mFiles;
    const std::string& mFile;
    const Luau::Module* mModule;
    std::vector<Finding>& mFindings;
    std::vector<Finding>& mConstants;
    std::set<std::pair<std::string, u32>>& mRequireLines; // whose own errors stand for the checker's
    bool mKeepsState;                                     // look for module state
    u32 mDepth = 0;                                       // functions around
    std::set<const Luau::AstLocal*> mData;                // the locals that hold a data file
};

// ---------------------------------------------------------------------------
// The checker
// ---------------------------------------------------------------------------

struct Config final : Luau::ConfigResolver
{
    Luau::Config config;

    Config()
    {
        config.mode = Luau::Mode::Strict;
        // All lints but those of layout, and the one for globals, which cannot be written at all.
        for (int code = 1; code < Luau::LintWarning::Code__Count; ++code)
        {
            config.enabledLint.enableWarning(Luau::LintWarning::Code(code));
        }
        for (const Luau::LintWarning::Code code :
             {Luau::LintWarning::Code_SameLineStatement, Luau::LintWarning::Code_MultiLineStatement,
              Luau::LintWarning::Code_GlobalUsedAsLocal})
        {
            config.enabledLint.disableWarning(code);
        }
    }

    const Luau::Config& getConfig(const Luau::ModuleName&, const Luau::TypeCheckLimits&) const override
    {
        return config;
    }
};

// What the machine takes from the language (OpenLibraries and TakeSeeder in Vm.cpp).
void RemoveMissingGlobals(Luau::GlobalTypes& globals)
{
    auto& bindings = globals.globalScope->bindings;
    for (auto it = bindings.begin(); it != bindings.end();)
    {
        const std::string_view name = it->first.c_str();
        const bool missing = name == "os" || name == "getfenv" || name == "setfenv" || name == "newproxy" ||
                             name == "collectgarbage" || name == "gcinfo" || name == "loadstring";
        if (name == "math")
        {
            if (auto* math = Luau::getMutable<Luau::TableType>(Luau::follow(it->second.typeId)))
            {
                math->props.erase("randomseed");
            }
        }
        it = missing ? bindings.erase(it) : std::next(it);
    }
}

std::string OneLine(std::string text)
{
    for (size_t at = text.find('\n'); at != std::string::npos; at = text.find('\n', at))
    {
        const size_t end = std::min(text.find_first_not_of(" \t\r\n", at), text.size());
        text.replace(at, end - at, " ");
    }
    return text;
}

} // namespace

bool CheckResult::Passed() const
{
    return std::none_of(findings.begin(), findings.end(), [](const Finding& finding) { return finding.error; });
}

CheckResult CheckScripts(const Source& scripts, const Api& api)
{
    CheckResult result;
    Files files{scripts, api.GetLibrary(), {}};
    std::vector<Luau::ModuleName> own;
    for (const SourceFile& file : scripts.List())
    {
        files.names.insert(file.name);
        own.push_back(file.name);
    }
    result.files = u32(own.size());
    for (const SourceFile& file : api.GetLibrary().List())
    {
        files.names.insert(file.name);
    }
    for (const std::string& name : own)
    {
        const std::optional<std::string> text = scripts.Read(name);
        std::string problem;
        if (!text)
        {
            result.findings.push_back({files.PathOf(name), 1, 1, "cannot be read", true});
        }
        else if (IsData(name) && !json::Parse(*text, &problem))
        {
            // The parser names the byte.
            const size_t at = problem.rfind("byte ");
            const size_t byte = at == std::string::npos
                                    ? 0
                                    : std::min<size_t>(std::strtoull(&problem[at + 5], nullptr, 10), text->size());
            const std::string_view before = std::string_view(*text).substr(0, byte);
            const u32 line = 1 + u32(std::count(before.begin(), before.end(), '\n'));
            const size_t start = before.rfind('\n');
            const u32 column = u32(start == std::string_view::npos ? byte + 1 : byte - start);
            result.findings.push_back({files.PathOf(name), line, column, problem, true});
        }
    }

    Resolver resolver(files);
    Config config;
    Luau::FrontendOptions options;
    options.runLintChecks = true;
    options.retainFullTypeGraphs = true; // for Walk
    // The new solver: it follows setmetatable classes such as the library's, where the old one takes a method's `self`
    // for another type than the class it belongs to and rejects correct code. With no flag of the language set, so
    // that nothing process-wide changes.
    Luau::Frontend frontend(Luau::SolverMode::New, &resolver, &config, options);
    Luau::registerBuiltinGlobals(frontend, frontend.globals);
    RemoveMissingGlobals(frontend.globals);
    const std::string definitions = api.WriteDefinitions();
    const Luau::LoadDefinitionFileResult loaded =
        frontend.loadDefinitionFile(frontend.globals, frontend.globals.globalScope, definitions, "@air", false);
    if (!loaded.success)
    {
        const std::string file(kDefinitions);
        for (const Luau::ParseError& error : loaded.parseResult.errors)
        {
            result.findings.push_back({file, error.getLocation().begin.line + 1, error.getLocation().begin.column + 1,
                                       error.getMessage(), true});
        }
        if (loaded.module)
        {
            for (const Luau::TypeError& error : loaded.module->errors)
            {
                result.findings.push_back({file, error.location.begin.line + 1, error.location.begin.column + 1,
                                           OneLine(Luau::toString(error)), true});
            }
        }
    }
    Luau::freeze(frontend.globals.globalTypes);

    std::set<std::pair<std::string, u32>> requireLines;
    std::vector<Finding> unknownGlobals, constants;
    struct TypeError
    {
        Finding finding;
        bool require = false; // it is about one
        bool extends = false; // a field that is not there is written: the same is told as one that is read
    };
    std::vector<TypeError> typeErrors;
    try
    {
        frontend.queueModuleCheck(own);
        for (const Luau::ModuleName& name : frontend.checkQueuedModules())
        {
            const std::optional<Luau::CheckResult> checked = frontend.getCheckResult(name, false);
            const Luau::SourceModule* source = frontend.getSourceModule(name);
            if (!checked || !source)
            {
                continue;
            }
            if (source->root && !IsData(name))
            {
                const Luau::ModulePtr module = frontend.moduleResolver.getModule(name);
                const bool strict = module && module->mode == Luau::Mode::Strict;
                Walk walk(files, name, strict ? module.get() : nullptr, result.findings, constants, requireLines);
                source->root->visit(&walk);
            }
            for (const Luau::TypeError& error : checked->errors)
            {
                Finding finding{files.PathOf(error.moduleName), error.location.begin.line + 1,
                                error.location.begin.column + 1,
                                OneLine(Luau::toString(error, Luau::TypeErrorToStringOptions{&resolver})), true};
                typeErrors.push_back({std::move(finding), Luau::get<Luau::UnknownRequire>(error) != nullptr,
                                      Luau::get<Luau::CannotExtendTable>(error) != nullptr});
            }
            const auto lint = [&](const Luau::LintWarning& warning)
            {
                const bool unknown = warning.code == Luau::LintWarning::Code_UnknownGlobal;
                Finding finding{files.PathOf(name), warning.location.begin.line + 1, warning.location.begin.column + 1,
                                std::format("{}: {}", Luau::LintWarning::getName(warning.code), warning.text), unknown};
                (unknown ? unknownGlobals : result.findings).push_back(std::move(finding));
            };
            // What the parser made of a broken file would only add noise.
            if (!source->parseErrors.empty())
            {
                continue;
            }
            std::for_each(checked->lintResult.errors.begin(), checked->lintResult.errors.end(), lint);
            std::for_each(checked->lintResult.warnings.begin(), checked->lintResult.warnings.end(), lint);
        }
    }
    catch (const std::exception& error) // the checker's own failure
    {
        result.findings.push_back(
            {std::string(kDefinitions), 1, 1, std::format("the type checker failed: {}", error.what()), true});
    }

    // Everything is told once, by the message that says more.
    std::set<std::tuple<std::string, u32, u32>> told;
    std::stable_partition(typeErrors.begin(), typeErrors.end(), [](const TypeError& error) { return !error.extends; });
    for (TypeError& error : typeErrors)
    {
        Finding& finding = error.finding;
        const bool known = (error.require && requireLines.contains({finding.file, finding.line})) ||
                           (error.extends && told.contains({finding.file, finding.line, finding.column}));
        if (!known)
        {
            told.insert({finding.file, finding.line, finding.column});
            result.findings.push_back(std::move(finding));
        }
    }
    const auto addNew = [&](std::vector<Finding>& more)
    {
        for (Finding& finding : more)
        {
            if (!told.contains({finding.file, finding.line, finding.column}))
            {
                result.findings.push_back(std::move(finding));
            }
        }
    };
    addNew(unknownGlobals);
    for (const Finding& finding : result.findings) // a field's name that is none is a constant too
    {
        told.insert({finding.file, finding.line, finding.column});
    }
    addNew(constants);
    const auto order = [](const Finding& a, const Finding& b)
    { return std::tie(a.file, a.line, a.column, a.message) < std::tie(b.file, b.line, b.column, b.message); };
    std::sort(result.findings.begin(), result.findings.end(), order);
    result.findings.erase(std::unique(result.findings.begin(), result.findings.end()), result.findings.end());
    return result;
}

} // namespace air::script
