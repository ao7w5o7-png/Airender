local storm = require("./storm")

return {
    ["a world of the tests' own"] = function()
        for _ = 1, 200 do
            pcall(air.testing.begin)
            storm.run(40)
            pcall(air.testing.finish)
        end
    end,
}
