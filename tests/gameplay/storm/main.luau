local storm = require("./storm")

return {
    controls = { move = { left = { "A" }, right = { "D" }, stick = "left" }, jump = { keys = { "Space" } } },
    scene = {
        models = {
            ball = { shape = "sphere", size = vector.one, count = 30 },
            crate = { shape = "box", size = vector.one, count = 5 },
        },
    },
    start = function()
        return {}
    end,
    step = function()
        storm.run(40)
    end,
    frame = function()
        storm.run(5)
    end,
    values = function()
        return storm.worked()
    end,
}
