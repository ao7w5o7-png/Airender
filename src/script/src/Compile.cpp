#include "Compile.h"

#include <Luau/BytecodeBuilder.h>
#include <Luau/Compiler.h>
#include <Luau/Parser.h>

#include <format>

namespace air::script
{

Compiled Compile(const std::string& chunkName, const std::string& source, const CompileSettings& settings)
{
    Luau::CompileOptions options;
    options.optimizationLevel = settings.traceable ? 1 : 2;
    options.debugLevel = settings.traceable ? 2 : 1; // 1 keeps the names of functions, and lines
    options.typeInfoLevel = 1; // the types that scripts state, for machine code of any module (NativeCode::All)
    const std::string path = chunkName.empty() ? chunkName : chunkName.substr(1);
    Compiled compiled;
    const auto fail = [&](const Luau::Location& location, const char* message)
    { compiled.error = std::format("{}:{}: {}", path, location.begin.line + 1, message); };
    try
    {
        Luau::BytecodeBuilder builder;
        Luau::compileOrThrow(builder, source, options);
        compiled.bytecode = builder.getBytecode();
    }
    catch (const Luau::ParseErrors& errors)
    {
        const Luau::ParseError& first = errors.getErrors().front();
        fail(first.getLocation(), first.what());
    }
    catch (const Luau::CompileError& error)
    {
        fail(error.getLocation(), error.what());
    }
    return compiled;
}

} // namespace air::script
