--!strict

-- tone.wav lasts half a second (GameplayTests.cpp writes it).

local Test = require("@air/test")

local audio = air.audio

local function step(count: number)
    for _ = 1, count do
        air.testing.begin()
        air.testing.finish()
    end
end

return {
    ["a sound ends when its time is over"] = function()
        local voice = audio.play("tone.wav")
        step(29)
        Test.equal(audio.isPlaying(voice), true)
        step(2)
        Test.equal(audio.isPlaying(voice), false)
        audio.stop(voice) -- which is no mistake
        audio.setVolume(voice, 0.5)
    end,

    ["one an octave up is over in half the time"] = function()
        local voice = audio.play("tone.wav", { pitch = 2, volume = 0.5, bus = "interface" })
        step(16)
        Test.equal(audio.isPlaying(voice), false)
    end,

    ["one that goes round ends when it is stopped or its body goes"] = function()
        local body = air.physics.createSphere(1)
        local first = audio.play("tone.wav", { loop = true })
        local second = audio.play("tone.wav", { loop = true, body = body })
        step(100)
        Test.equal({ audio.isPlaying(first), audio.isPlaying(second) }, { true, true })
        audio.stop(first)
        air.physics.destroy(body)
        step(1)
        Test.equal({ audio.isPlaying(first), audio.isPlaying(second) }, { false, false })
        Test.fails(function()
            audio.play("tone.wav", { body = body })
        end, "this body was destroyed")
    end,

    ["a pitch or a volume that nobody could play is a mistake"] = function()
        Test.fails(function()
            audio.play("tone.wav", { pitch = 0 })
        end, "(setup.pitch): expected a number from 0.125 to 8, got number 0")
        local voice = audio.play("tone.wav")
        Test.fails(function()
            audio.setPitch(voice, -1)
        end, "the pitch is -1: it must lie between 0.125 and 8")
        Test.fails(function()
            audio.setVolume(voice, math.huge)
        end, "(volume): expected a finite number, got number inf")
        Test.fails(function()
            audio.setVolume(voice, -1)
        end, "the volume is -1: it must lie between 0 and 8")
    end,

    ["a file beside the assets' folder is not there"] = function()
        Test.fails(function()
            audio.play("../tone.wav")
        end, "cannot be played")
    end,

    ["a file that is not there is a mistake"] = function()
        Test.fails(function()
            audio.play("tune.wav")
        end, '"tune.wav" cannot be played')
    end,

    ["with all voices taken the one that ends first gives way"] = function()
        local voices = {}
        for i = 1, 64 do
            table.insert(voices, audio.play("tone.wav", { loop = i > 1 }))
        end
        local late = audio.play("tone.wav", { loop = true })
        Test.equal({ audio.isPlaying(voices[1]), audio.isPlaying(late) }, { false, true })
        Test.fails(function()
            audio.play("tone.wav")
        end, "all 64 voices go round")
    end,
}
