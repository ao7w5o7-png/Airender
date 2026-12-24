// The machine: calls, bindings and their errors, limits, and that scripts reach nothing else.

#include "TestFramework.h"
#include "air/script/Vm.h"

#include <algorithm>
#include <string>
#include <vector>

using namespace air;

namespace
{

struct Vec
{
    float x = 0.0f, y = 0.0f, z = 0.0f;
};

struct BodyId
{
    u32 value = 0;
};

enum class Motion
{
    Static,
    Dynamic
};

struct Blast
{
    Vec position;
    float radius = 5.0f;
    Motion motion = Motion::Dynamic;
    std::optional<std::string> name;
};

// What a host gives a machine to work on.
struct Board
{
    std::vector<Blast> blasts;
    int calls = 0;

    int Count() const { return int(blasts.size()); }
};

} // namespace

template <> struct air::script::Handle<BodyId>
{
    static constexpr std::string_view kName = "Body";
    static constexpr std::string_view kAbout = "A body.";
    static u64 Pack(BodyId id) { return u64(id.value) + 1; }
    static BodyId Unpack(u64 bits) { return {u32(bits - 1)}; }
};

template <> struct air::script::Enum<Motion>
{
    static constexpr std::string_view kName = "Motion";
    static constexpr EnumValue<Motion> kValues[] = {{"static", Motion::Static}, {"dynamic", Motion::Dynamic}};
};

template <> struct air::script::Record<Blast>
{
    static constexpr std::string_view kName = "Blast";
    static constexpr std::string_view kAbout = "An explosion.";
    static constexpr auto kFields = std::tuple(Required("position", &Blast::position, "Its centre."),
                                               Field("radius", &Blast::radius, "m", {0.1, 1000.0}),
                                               Field("motion", &Blast::motion, ""), Field("name", &Blast::name, ""));
};

namespace
{

void Explode(Board& board, const Blast& blast)
{
    board.blasts.push_back(blast);
}

std::tuple<std::optional<double>, Vec, BodyId> CastRay(Board& board, Vec origin, Vec direction, float reach)
{
    ++board.calls;
    if (reach <= 0.0f)
    {
        script::Fail("a ray needs a reach, not {}", reach);
    }
    return {reach > 5.0f ? std::optional<double>(reach) : std::nullopt,
            {origin.x + direction.x, origin.y + direction.y, origin.z + direction.z},
            {7}};
}

Motion Toggle(Motion motion)
{
    return motion == Motion::Static ? Motion::Dynamic : Motion::Static;
}

u32 Index(BodyId body)
{
    return body.value;
}

std::vector<BodyId> Bodies(u32 count)
{
    std::vector<BodyId> bodies;
    for (u32 i = 0; i < count; ++i)
    {
        bodies.push_back({i});
    }
    return bodies;
}

int Half(u8 value, std::optional<bool> up)
{
    return up.value_or(false) ? (value + 1) / 2 : value / 2;
}

script::Api& TestApi()
{
    static script::Api api;
    static const bool filled = []
    {
        script::AddCoreModules(api);
        api.Module("test.board", "A board.")
            .Function<&Explode>("explode", "blast", "Sets one off.")
            .Function<&CastRay>("castRay", "origin, direction, reach", "What a ray meets.")
            .Function<&Board::Count>("count", "", "How many.")
            .Constant("size", 8.0, "Fields on a side.");
        api.Module("test.plain")
            .Function<&Toggle>("toggle", "motion", "")
            .Function<&Index>("index", "body", "")
            .Function<&Bodies>("bodies", "count", "")
            .Function<&Half>("half", "value, up", "");
        return true;
    }();
    (void)filled;
    return api;
}

// A machine that keeps its errors for the test.
struct Fixture
{
    explicit Fixture(script::VmDesc desc = {}) : vm(Fill(std::move(desc))) { vm.Provide(&board); }

    script::VmDesc Fill(script::VmDesc desc)
    {
        desc.api = &TestApi();
        desc.onError = [this](const script::Error& error) { errors.push_back(error); };
        return desc;
    }
    // The text of an expression's value, or of the error it ended with.
    std::string Eval(const std::string& expression)
    {
        errors.clear();
        const std::optional<script::Ref> result = vm.Run("test", "return tostring(" + expression + ")");
        if (!result)
        {
            return errors.empty() ? "no error reported" : errors[0].message;
        }
        const std::optional<script::Ref> identity = vm.Run("identity", "return function(value) return value end");
        return vm.Evaluate<std::string>(*identity, *result).value_or("not a string");
    }
    std::string Run(const std::string& source)
    {
        errors.clear();
        return vm.Run("test", source) ? "" : errors.empty() ? "no error reported" : errors[0].message;
    }

    std::vector<script::Error> errors;
    Board board;
    script::Vm vm;
};

bool Holds(const std::string& text, std::string_view part)
{
    if (text.find(part) == std::string::npos)
    {
        std::printf("  \"%s\" does not hold \"%s\"\n", text.c_str(), std::string(part).c_str());
        return false;
    }
    return true;
}

} // namespace

TEST(Script_Vm_CallsAScriptFunctionAndTakesItsResult)
{
    Fixture test;
    const std::optional<script::Ref> add = test.vm.Run("add", "return function(a, b) return a + b end");
    EXPECT(add && add->IsValid());
    EXPECT(test.vm.Evaluate<double>(*add, 2.0, 0.5) == 2.5);
    EXPECT(test.vm.Evaluate<int>(*add, 2, 3) == 5);
    // The result is of another type than the host asked for.
    EXPECT(!test.vm.Evaluate<bool>(*add, 2, 3));
    EXPECT(Holds(test.errors.back().message, "expected boolean, got number 5"));
}

TEST(Script_Vm_ConvertsEveryKindOfValue)
{
    Fixture test;
    EXPECT(test.Eval("test.plain.toggle('static')") == "dynamic");
    EXPECT(test.Eval("test.plain.toggle('dynamic')") == "static");
    EXPECT(test.Eval("#test.plain.bodies(3)") == "3");
    EXPECT(test.Eval("test.plain.index(test.plain.bodies(3)[3])") == "2");
    EXPECT(test.Eval("test.plain.bodies(3)[2] == test.plain.bodies(2)[2]") == "true");
    EXPECT(test.Eval("({[test.plain.bodies(1)[1]] = 'found'})[test.plain.bodies(1)[1]]") == "found");
    EXPECT(test.Eval("typeof(test.plain.bodies(1)[1])") == "Body");
    EXPECT(test.Eval("test.plain.half(5)") == "2");
    EXPECT(test.Eval("test.plain.half(5, true)") == "3");
    EXPECT(test.Eval("test.board.size") == "8");
    EXPECT(test.Eval("select('#', test.board.castRay(vector.zero, vector.one, 9))") == "3");
    EXPECT(test.Eval("(test.board.castRay(vector.zero, vector.one, 9))") == "9");
    EXPECT(test.Eval("(test.board.castRay(vector.zero, vector.one, 1))") == "nil");
    EXPECT(test.Eval("(select(2, test.board.castRay(vector.create(1, 2, 3), vector.one, 1)))") == "2, 3, 4");
    EXPECT(test.board.calls == 4);
}

TEST(Script_Vm_ReadsRecordsAndKeepsTheirDefaults)
{
    Fixture test;
    EXPECT(test.Run("test.board.explode({position = vector.create(1, 2, 3), name = 'big'})").empty());
    EXPECT(test.board.blasts.size() == 1 && test.board.blasts[0].position.y == 2.0f);
    EXPECT(test.board.blasts[0].radius == 5.0f && test.board.blasts[0].name == "big");
    EXPECT(test.Eval("test.board.count()") == "1");
}

TEST(Script_Vm_ErrorsNameTheLineTheFunctionAndTheArgument)
{
    Fixture test;
    const auto fails = [&](const std::string& source, std::string_view message)
    { return Holds(test.Run(source), message); };
    EXPECT(fails("\n\nlocal x = nil\nx.y = 1", "test:4: attempt to index nil with 'y'"));
    EXPECT(fails("test.board.castRay(vector.zero, 'up', 1)",
                 "test:1: test.board.castRay: argument 2 (direction): expected vector, got string \"up\""));
    EXPECT(fails("test.board.castRay(vector.zero, vector.one)", "argument 3 (reach): expected number, got nothing"));
    EXPECT(fails("test.board.castRay(vector.zero, vector.one, 0)", "test.board.castRay: a ray needs a reach, not 0"));
    EXPECT(fails("test.board.explode()", "test.board.explode: argument 1 (blast): expected Blast, got nothing"));
    EXPECT(fails("test.board.explode({radius = 1})",
                 "test.board.explode: argument 1 (blast): Blast needs its field position"));
    EXPECT(fails("test.board.explode({position = vector.zero, raduis = 1})", "Blast has no field raduis (it has "));
    EXPECT(fails("test.board.explode({position = vector.zero, motion = 'fast'})",
                 "argument 1 (blast.motion): expected Motion (static, dynamic), got string \"fast\""));
    EXPECT(fails("test.plain.half(300)", "expected a whole number from 0 to 255, got number 300"));
    EXPECT(fails("test.plain.half(1.5)", "got number 1.5"));
    EXPECT(fails("test.plain.index(5)", "expected Body, got number 5"));
    EXPECT(fails("local = 5", "test:1: "));
    test.vm.Provide<Board>(nullptr);
    EXPECT(fails("test.board.count()", "test.board.count: there is no "));
}

TEST(Script_Vm_ReadsDataOutOfTables)
{
    Fixture test;
    using Sizes = std::map<std::string, std::vector<double>>;
    const std::optional<script::Ref> good = test.vm.Run("good", "return {a = {1, 2}, b = {}}");
    const std::optional<Sizes> sizes = test.vm.Read<Sizes>(*good, "sizes");
    EXPECT(sizes && sizes->size() == 2 && sizes->at("a") == (std::vector<double>{1.0, 2.0}));
    const std::optional<script::Ref> bad = test.vm.Run("bad", "return {a = {1, 'x'}}");
    const std::optional<script::Ref> list = test.vm.Run("list", "return {{1}}");
    for (int i = 0; i < 1000; ++i) // a failure leaves nothing on the machine's stack
    {
        EXPECT(!test.vm.Read<Sizes>(*bad, "sizes"));
    }
    EXPECT(test.errors.back().message == "sizes.a[2]: expected number, got string \"x\"");
    EXPECT(!test.vm.Read<Sizes>(*list, "sizes") && Holds(test.errors.back().message, "expected string, got number 1"));
}

TEST(Script_Vm_TracesHoldTheCallsAndTheirLocals)
{
    Fixture test;
    test.Run("local function inner(target) local fuel = tonumber('12.5')\nreturn target.body + fuel end\n"
             "local function outer() inner(nil) return 1 end\nouter()");
    EXPECT(test.errors.size() == 1);
    const std::string& trace = test.errors[0].trace;
    EXPECT(Holds(trace, "test:2 in inner"));
    EXPECT(Holds(trace, "target = nil, fuel = 12.5"));
    EXPECT(Holds(trace, "test:3 in outer"));
    EXPECT(Holds(trace, "test:4 in the module's body"));
}

TEST(Script_Vm_GoesOnAfterAnError)
{
    Fixture test;
    const std::optional<script::Ref> fail = test.vm.Run("fail", "return function() error('no') end");
    const std::optional<script::Ref> fine = test.vm.Run("fine", "return function(a) return a end");
    EXPECT(fail && fine);
    for (int i = 0; i < 100; ++i)
    {
        EXPECT(!test.vm.Call(*fail));
        EXPECT(test.vm.Evaluate<int>(*fine, i) == i);
    }
    EXPECT(test.errors.size() == 100 && test.vm.GetStats().errors == 100);
}

TEST(Script_Vm_ReachesNothingOutside)
{
    Fixture test;
    for (const char* name : {"os", "io", "loadstring", "load", "dofile", "getfenv", "setfenv", "package", "newproxy",
                             "collectgarbage", "math.randomseed"})
    {
        EXPECT(test.Eval(name) == "nil");
    }
    EXPECT(Holds(test.Run("count = 1"), "readonly"));
    EXPECT(Holds(test.Run("math.pi = 3"), "readonly"));
    EXPECT(Holds(test.Run("test.board.size = 3"), "readonly"));
    EXPECT(Holds(test.Run("test.board = nil"), "readonly"));
    EXPECT(Holds(test.Run("test = nil"), "readonly"));
    EXPECT(Holds(test.Run("getmetatable('').__index = nil"), "readonly"));
}

TEST(Script_Vm_EndsACallThatTakesTooLong)
{
    Fixture test({.callLimit = 0.05});
    EXPECT(Holds(test.Run("while true do end"), "the call took longer than 0.05 s"));
    // Catching the error does not get around it.
    EXPECT(Holds(test.Run("while true do pcall(function() while true do end end) end"), "took longer"));
    EXPECT(test.Eval("1 + 1") == "2");
}

TEST(Script_Vm_ProfileNamesTheFunctionsThatTakeTheTime)
{
    // With and without a limit for the calls: both live at the same place of the machine.
    for (const double limit : {0.0, 60.0})
    {
        script::Vm vm({.callLimit = limit});
        const std::optional<script::Ref> module = vm.Run("rules", R"(
local function work(count: number): number
    local total = 0
    for index = 1, count do
        total += math.sqrt(index)
    end
    return total
end
local function again(depth: number): number
    return if depth == 0 then work(200000) else again(depth - 1) + 1
end
return { step = function() return again(5) + work(1000) end }
)");
        const script::Ref step = vm.GetField(*module, "step");
        vm.StartProfile();
        EXPECT(vm.Call(step));
        const std::vector<script::FunctionTime> functions = vm.StopProfile();
        const auto find = [&](std::string_view name)
        {
            const auto found = std::ranges::find(functions, name, &script::FunctionTime::name);
            return found == functions.end() ? script::FunctionTime() : *found;
        };
        EXPECT(!functions.empty() && functions[0].name == "work" && functions[0].module == "rules");
        EXPECT(find("work").line == 2 && find("again").line == 9 && find("step").line == 12);
        EXPECT(find("work").ownMs > 0.0 && find("work").ownMs == find("work").allMs);
        // One that calls itself counts once, and its caller has at least its time.
        EXPECT(find("again").allMs >= find("again").ownMs && find("again").allMs <= find("step").allMs);
        EXPECT(find("step").allMs >= 0.9 * find("work").allMs);
        EXPECT(vm.Call(step) && vm.StopProfile().empty()); // it has ended
    }
}

// What a coroutine does is part of the function that resumes it, as if it had called it.
TEST(Script_Vm_ProfileFollowsCoroutines)
{
    script::Vm vm;
    const std::optional<script::Ref> module = vm.Run("tasks", R"(
local function work(count: number): number
    local total = 0
    for index = 1, count do
        total += math.sqrt(index)
    end
    return total
end
local function inner()
    for _ = 1, 4 do
        work(20000)
        coroutine.yield()
    end
    error("done")
end
local function outer()
    local task = coroutine.create(inner)
    while coroutine.resume(task) do
        coroutine.yield()
    end
end
local function run()
    local task = coroutine.wrap(outer)
    for _ = 1, 4 do
        task()
        for _ = 1, 100 do
            coroutine.resume(coroutine.create(function() return {} end)) -- others come and go
        end
    end
    work(2000)
end
return { step = run }
)");
    const script::Ref step = vm.GetField(*module, "step");
    vm.StartProfile();
    for (int i = 0; i < 5; ++i)
    {
        EXPECT(vm.Call(step));
        vm.CollectAllGarbage();
    }
    const std::vector<script::FunctionTime> functions = vm.StopProfile();
    const auto all = [&](std::string_view name)
    {
        const auto found = std::ranges::find(functions, name, &script::FunctionTime::name);
        return found == functions.end() ? 0.0 : found->allMs;
    };
    EXPECT(all("inner") > 0.0 && all("outer") >= all("inner") && all("run") >= all("work"));
    EXPECT(all("inner") > 0.8 * all("work") && all("inner") <= all("work") + 0.2 * all("run"));
}

TEST(Script_Vm_EndsACallThatTakesTooMuchMemory)
{
    Fixture test({.memoryLimit = size_t(4) << 20});
    EXPECT(Holds(test.Run("local t = {} while true do table.insert(t, string.rep('x', 1000) .. #t) end"),
                 "not enough memory: the machine's limit is 4 MB"));
    test.vm.CollectAllGarbage();
    EXPECT(test.vm.GetStats().memoryBytes < (size_t(2) << 20));
    EXPECT(test.Eval("1 + 1") == "2");
}

TEST(Script_Vm_HandsOverWhatIsBeyondTheLimit)
{
    // The limit is for scripts: arguments are the engine's, and no error could be reported while it hands them over.
    Fixture test({.memoryLimit = size_t(4) << 20});
    const std::optional<script::Ref> count = test.vm.Run("count", "return function(list) return #list end");
    const std::optional<script::Ref> copy = test.vm.Run("copy", "return function(list) return #table.clone(list) end");
    EXPECT(count && copy);
    const std::vector<double> many(1'000'000, 1.0);
    EXPECT(test.vm.Evaluate<int>(*count, many) == 1'000'000);
    EXPECT(!test.vm.Evaluate<int>(*copy, many));
    EXPECT(test.errors.size() == 1 && Holds(test.errors.back().message, "not enough memory"));
    test.vm.CollectAllGarbage();
    EXPECT(test.vm.Evaluate<int>(*copy, std::vector<double>(1000, 1.0)) == 1000);
}

TEST(Script_Vm_RefusesNumbersThatAreNone)
{
    Fixture test;
    EXPECT(Holds(test.Run("test.board.castRay(vector.zero, vector.one, 0/0)"), "(reach): expected number, got number"));
    // A float must be finite, a double may be without end.
    for (const char* number : {"math.huge", "-math.huge", "1e300"})
    {
        EXPECT(Holds(test.Run(std::format("test.board.castRay(vector.zero, vector.one, {})", number)),
                     "(reach): expected a finite number, got number"));
    }
    const std::optional<script::Ref> huge = test.vm.Run("huge", "return math.huge");
    EXPECT(huge && test.vm.Read<double>(*huge, "huge") == std::numeric_limits<double>::infinity());
    EXPECT(huge && !test.vm.Read<float>(*huge, "huge"));
    EXPECT(Holds(test.Run("test.board.explode({position = vector.zero, radius = 2000})"),
                 "(blast.radius): expected a number from 0.1 to 1000, got number 2000"));
    // The limits belong to it, also where 32 bits have a number a little below them.
    EXPECT(test.Run("test.board.explode({position = vector.zero, radius = 0.1})").empty());
    EXPECT(test.Run("test.board.explode({position = vector.zero, radius = 1000})").empty());
    // What normalizing nothing gives.
    EXPECT(Holds(test.Run("test.board.castRay(vector.zero, vector.normalize(vector.zero), 1)"),
                 "(direction): expected a vector of finite numbers, got vector"));
    EXPECT(Holds(test.Run("test.board.explode({position = vector.create(1, math.huge, 1)})"),
                 "(blast.position): expected a vector of finite numbers, got vector 1, inf, 1"));
}

TEST(Script_Vm_CollectsGarbageInItsBudget)
{
    Fixture test;
    const std::optional<script::Ref> litter =
        test.vm.Run("litter", "return function() local t for i = 1, 1000 do t = {i, i, i} end return #t end");
    EXPECT(litter.has_value());
    size_t highest = 0;
    for (int frame = 0; frame < 2000; ++frame)
    {
        EXPECT(test.vm.Evaluate<int>(*litter) == 3);
        test.vm.CollectGarbage(5.0);
        highest = std::max(highest, test.vm.GetStats().memoryBytes);
    }
    // 2000 frames of about 60 KB each, and never more than a few of them held.
    EXPECT(highest < (size_t(3) << 20));
}

TEST(Script_Vm_DrawsTheSameRandomNumbersFromTheSameSeed)
{
    const auto draw = [](u32 seed)
    {
        Fixture test({.seed = seed});
        return test.Eval("math.random(1, 1000000)");
    };
    EXPECT(draw(1) == draw(1));
    EXPECT(draw(1) != draw(2));
}

TEST(Script_Vm_NativeCodeComputesWhatTheInterpreterDoes)
{
    const std::string source = R"(
        local function mix(count: number)
            local v, sum = vector.create(0.1, 0.7, -0.3), 0
            for i = 1, count do
                v = vector.normalize(vector.cross(v, vector.create(i % 7, 1.5, -i % 3)) + v * 0.25)
                sum += math.sin(sum + v.x) * (i % 5) + v.y / 3
            end
            return air.debug.hash({v, sum})
        end
        return mix(20000)
    )";
    std::string hashes[2];
    for (const script::NativeCode native : {script::NativeCode::Off, script::NativeCode::All})
    {
        Fixture test({.native = native});
        const std::optional<script::Ref> hash = test.vm.Run("mix", source);
        EXPECT(hash.has_value());
        const std::optional<script::Ref> identity = test.vm.Run("identity", "return function(value) return value end");
        hashes[int(native != script::NativeCode::Off)] = test.vm.Evaluate<std::string>(*identity, *hash).value_or("");
        EXPECT(native == script::NativeCode::Off || test.vm.GetStats().nativeFunctions > 0);
    }
    EXPECT(hashes[0].size() == 16 && hashes[0] == hashes[1]);
}

TEST(Script_Vm_HashesDataByItsContents)
{
    Fixture test;
    EXPECT(test.Eval("air.debug.hash({a = 1, b = {2, 3}}) == air.debug.hash({b = {2, 3}, a = 1})") == "true");
    EXPECT(test.Eval("air.debug.hash({a = 1}) == air.debug.hash({a = 2})") == "false");
    EXPECT(test.Eval("air.debug.hash({1, 2}) == air.debug.hash({2, 1})") == "false");
    EXPECT(test.Eval("air.debug.hash({x = {}, y = {}}) == air.debug.hash({x = {}, z = {}})") == "false");
    EXPECT(test.Run("local a = {} a.self = a local b = {} b.self = b "
                    "assert(air.debug.hash(a) == air.debug.hash(b))")
               .empty());
    // Of what cannot be read, that it is there: a task that waits holds a thread and functions.
    EXPECT(test.Eval("air.debug.hash({print}) == air.debug.hash({function() end})") == "true");
    EXPECT(test.Eval("air.debug.hash({print}) == air.debug.hash({coroutine.create(print)})") == "false");
    EXPECT(test.Eval("air.debug.hash({print}) == air.debug.hash({})") == "false");
    EXPECT(Holds(test.Run("air.debug.hash({[{}] = 1})"), "a table as a key"));
}

TEST(Script_Vm_GuardKeepsAnErrorToItself)
{
    Fixture test;
    EXPECT(test.Eval("air.debug.guard('piece', function(a, b) assert(a + b == 3) end, 1, 2)") == "true");
    EXPECT(test.errors.empty());
    EXPECT(test.Eval("air.debug.guard('piece', function(a) return a.b end, nil)") == "false");
    EXPECT(test.errors.size() == 1 && Holds(test.errors[0].message, "attempt to index nil with 'b'"));
}

TEST(Script_Vm_ReadsAndWritesJson)
{
    Fixture test;
    EXPECT(test.Eval("air.json.parse('{\"a\": [1, 2, {\"b\": true}]}').a[3].b") == "true");
    EXPECT(test.Eval("select(2, air.json.parse('{')) ~= nil") == "true");
    EXPECT(test.Eval("air.json.write({b = 1, a = {true, 'x'}})") == "{\"a\":[true,\"x\"],\"b\":1}");
    EXPECT(Holds(test.Run("air.json.write({1, x = 2})"), "either a list or has names"));
    EXPECT(Holds(test.Run("local t = {} t.t = t air.json.write(t)"), "inside itself"));
}

TEST(Script_Api_WritesTheDefinitionsOfWhatItHolds)
{
    const std::string text = TestApi().WriteDefinitions();
    EXPECT(Holds(text, "declare extern type Body with\nend\n"));
    EXPECT(Holds(text, "export type Motion = \"static\" | \"dynamic\"\n"));
    EXPECT(Holds(text, "export type Blast = {\n    --- Its centre.\n    position: vector,\n    --- m, from 0.1 to "
                       "1000.\n    radius: number?,"));
    using script::detail::AboutWith;
    EXPECT(AboutWith("A size.", {0.5, 2.0}) == "A size. From 0.5 to 2." &&
           AboutWith("", {0.5, 2.0}) == "From 0.5 to 2.");
    EXPECT(AboutWith("A size.", {.least = 1.0}) == "A size. At least 1." &&
           AboutWith("m", {.most = 9.0}) == "m, at most 9.");
    EXPECT(AboutWith("A size", {}) == "A size");
    EXPECT(Holds(text, "        castRay: (origin: vector, direction: vector, reach: number) -> "
                       "(number?, vector, Body),\n"));
    EXPECT(Holds(text, "        explode: (blast: Blast) -> (),\n"));
    EXPECT(Holds(text, "        half: (value: number, up: boolean?) -> number,\n"));
    EXPECT(Holds(text, "        bodies: (count: number) -> { Body },\n"));
    EXPECT(Holds(text, "        size: number,\n"));
}
