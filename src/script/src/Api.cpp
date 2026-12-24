#include "air/script/Api.h"

#include "VmImpl.h"

#include "air/core/Assert.h"

#include <algorithm>
#include <cmath>

namespace air::script
{

namespace
{

std::vector<std::string> SplitNames(std::string_view text)
{
    std::vector<std::string> names;
    while (!text.empty())
    {
        const size_t comma = text.find(',');
        std::string_view name = text.substr(0, comma);
        while (name.starts_with(' '))
        {
            name.remove_prefix(1);
        }
        names.emplace_back(name);
        text.remove_prefix(comma == std::string_view::npos ? text.size() : comma + 1);
    }
    return names;
}

// Comment lines, broken before they get too long for an editor's tooltip.
void WriteAbout(std::string& out, std::string_view about, std::string_view indent)
{
    constexpr size_t kWidth = 110;
    while (!about.empty())
    {
        size_t length = std::min(about.find('\n'), about.size());
        if (length > kWidth)
        {
            const size_t space = about.rfind(' ', kWidth);
            length = space == std::string_view::npos ? length : space;
        }
        out += std::format("{}--- {}\n", indent, about.substr(0, length));
        about.remove_prefix(std::min(length + 1, about.size()));
    }
}

} // namespace

ApiModule& ApiModule::Add(std::string_view name, std::string_view parameters, const std::vector<std::string>& types,
                          const std::string& result, std::string_view about, NativeFunction call)
{
    CheckName(name);
    std::vector<std::string> names = SplitNames(parameters);
    AIR_CHECK(names.size() == types.size(), "{}.{} takes {} parameters and names {}", mName, name, types.size(),
              names.size());
    std::string signature = "(";
    for (size_t i = 0; i < types.size(); ++i)
    {
        signature += std::format("{}{}: {}", i ? ", " : "", names[i], types[i]);
    }
    signature += ") -> " + result;
    mFunctions.push_back({std::string(name), std::format("{}.{}", mName, name), std::move(signature),
                          std::string(about), std::move(names), call});
    return *this;
}

ApiModule& ApiModule::Constant(std::string_view name, double value, std::string_view about)
{
    CheckName(name);
    mConstants.push_back({std::string(name), value, std::string(about)});
    return *this;
}

ApiModule& ApiModule::Raw(std::string_view name, std::string_view signature, std::string_view about,
                          NativeFunction call)
{
    CheckName(name);
    mFunctions.push_back(
        {std::string(name), std::format("{}.{}", mName, name), std::string(signature), std::string(about), {}, call});
    return *this;
}

void ApiModule::CheckName(std::string_view name) const
{
    const auto same = [&](const auto& entry) { return entry.name == name; };
    AIR_CHECK(std::none_of(mFunctions.begin(), mFunctions.end(), same) &&
                  std::none_of(mConstants.begin(), mConstants.end(), same),
              "{}.{} is registered twice", mName, name);
}

ApiModule& Api::Module(std::string_view name, std::string_view about)
{
    for (ApiModule& module : mModules)
    {
        if (module.GetName() == name)
        {
            return module;
        }
    }
    AIR_CHECK(!name.empty() && std::count(name.begin(), name.end(), '.') <= 1, "'{}' cannot name a script module",
              name);
    return mModules.emplace_back(*this, name, about);
}

void Api::AddType(ApiType type)
{
    const auto known =
        std::find_if(mTypes.begin(), mTypes.end(), [&](const ApiType& other) { return other.name == type.name; });
    if (known == mTypes.end())
    {
        mTypes.push_back(std::move(type));
        return;
    }
    AIR_CHECK(known->definition == type.definition && known->handleTag == type.handleTag,
              "two different types are bound as {}", type.name);
}

void Api::AddLibrary(std::string_view (*list)(size_t index, std::string_view& name))
{
    std::string_view name;
    for (size_t i = 0;; ++i)
    {
        const std::string_view text = list(i, name);
        if (name.empty())
        {
            return;
        }
        const std::string file = "@air/" + std::string(name);
        AIR_CHECK(!mLibrary.Read(file), "two script libraries hold {}", file);
        mLibrary.Set(file, std::string(text));
    }
}

const ApiFunction* Api::FindFunction(std::string_view fullName) const
{
    for (const ApiModule& module : mModules)
    {
        for (const ApiFunction& function : module.GetFunctions())
        {
            if (function.fullName == fullName)
            {
                return &function;
            }
        }
    }
    return nullptr;
}

std::string Api::WriteDefinitions() const
{
    std::string out = "-- What the engine offers scripts. Written by `aircli script types`: do not edit.\n\n";
    for (const ApiType& type : mTypes)
    {
        out += type.definition + "\n";
    }
    std::vector<std::string> globals;
    for (const ApiModule& module : mModules)
    {
        const std::string global = module.GetName().substr(0, module.GetName().find('.'));
        if (std::find(globals.begin(), globals.end(), global) == globals.end())
        {
            globals.push_back(global);
        }
    }
    const auto writeMembers = [&](const ApiModule& module, const std::string& indent)
    {
        for (const ApiConstant& constant : module.GetConstants())
        {
            WriteAbout(out, constant.about, indent);
            out += std::format("{}{}: number,\n", indent, constant.name);
        }
        for (const ApiFunction& function : module.GetFunctions())
        {
            WriteAbout(out, function.about, indent);
            out += std::format("{}{}: {},\n", indent, function.name, function.signature);
        }
    };
    for (const std::string& global : globals)
    {
        out += std::format("declare {}: {{\n", global);
        for (const ApiModule& module : mModules)
        {
            if (module.GetName() == global)
            {
                writeMembers(module, "    ");
            }
            else if (module.GetName().starts_with(global + "."))
            {
                WriteAbout(out, module.GetAbout(), "    ");
                out += std::format("    {}: {{\n", module.GetName().substr(global.size() + 1));
                writeMembers(module, "        ");
                out += "    },\n";
            }
        }
        out += "}\n";
    }
    return out;
}

namespace detail
{

void DefineEnum(Api& api, std::string_view name, const std::vector<std::string_view>& values)
{
    std::string text = std::format("export type {} =", name);
    for (size_t i = 0; i < values.size(); ++i)
    {
        text += std::format("{} \"{}\"", i ? " |" : "", values[i]);
    }
    api.AddType({std::string(name), text + "\n"});
}

std::string AboutWith(std::string_view about, const Limits& limits)
{
    const bool least = std::isfinite(limits.least), most = std::isfinite(limits.most);
    if (!least && !most)
    {
        return std::string(about);
    }
    // "Its size. From 0.1 to 10." and "m, from 0.1 to 10."
    const bool sentence = about.empty() || about.ends_with('.');
    const std::string_view before = about.empty() ? "" : sentence ? " " : ", ";
    return least && most
               ? std::format("{}{}{}rom {:g} to {:g}.", about, before, sentence ? 'F' : 'f', limits.least, limits.most)
           : least ? std::format("{}{}{}t least {:g}.", about, before, sentence ? 'A' : 'a', limits.least)
                   : std::format("{}{}{}t most {:g}.", about, before, sentence ? 'A' : 'a', limits.most);
}

void DefineRecord(Api& api, std::string_view name, std::string_view about, const std::vector<FieldText>& fields)
{
    std::string text;
    WriteAbout(text, about, "");
    text += std::format("export type {} = {{\n", name);
    for (const FieldText& field : fields)
    {
        WriteAbout(text, field.about, "    ");
        const bool optional = !field.required && !field.type.ends_with('?');
        text += std::format("    {}: {}{},\n", field.name, field.type, optional ? "?" : "");
    }
    api.AddType({std::string(name), text + "}\n"});
}

void DefineHandle(Api& api, std::string_view name, std::string_view about, int tag)
{
    std::string text;
    WriteAbout(text, about, "");
    text += std::format("declare extern type {} with\nend\n", name);
    api.AddType({std::string(name), std::move(text), tag});
}

void* RequireService(lua_State* lua, u32 index, const std::type_info& type)
{
    const auto& services = Vm::Of(lua).GetImpl().services;
    void* service = index < services.size() ? services[index] : nullptr;
    if (!service) [[unlikely]]
    {
        Fail("there is no {} here", type.name());
    }
    return service;
}

void PushFailure(lua_State* lua, int argument, const Failure& failure)
{
    lua_Debug self{};
    lua_getinfo(lua, 0, "n", &self);
    const std::string name = self.name ? self.name : "an engine function";
    std::string where;
    if (const auto* mismatch = dynamic_cast<const Mismatch*>(&failure))
    {
        const Api* api = Vm::Of(lua).GetDesc().api;
        const ApiFunction* function = api ? api->FindFunction(name) : nullptr;
        const size_t index = size_t(argument) - 1;
        where = function && index < function->parameters.size()
                    ? std::format("argument {} ({}{}): ", argument, function->parameters[index], mismatch->path)
                    : std::format("argument {}{}: ", argument, mismatch->path);
    }
    luaL_where(lua, 1); // the script's line
    const std::string message = std::format("{}: {}{}", name, where, failure.what());
    lua_pushlstring(lua, message.data(), message.size());
    lua_concat(lua, 2);
}

void RaisePushed(lua_State* lua)
{
    lua_error(lua);
}

} // namespace detail

} // namespace air::script
