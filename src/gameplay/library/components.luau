--!strict

--[[
The components that stand for something in the engine, for `components` of a game (@air/game takes them by itself): when
an entity goes, or loses one of them, the engine's part goes too.

    local crate = world:spawn({
        body = air.physics.createBox(vector.one, { position = place }),
        visual = air.scene.show("crate", place),
    })
    world:remove(crate) -- and both are gone

    body        a Body of air.physics; it knows its entity, so what it touches is told with it
    character   a Character of air.character; the same
    visual      a Visual of air.scene; it follows the entity's body or character, where it has one
    voice       a Voice of air.audio
]]

local World = require("./world")

-- An entity's picture goes where its body goes, or stands where its character's feet are.
local function follow(entity: any)
    if entity.visual and entity.body then
        air.scene.follow(entity.visual, entity.body)
    elseif entity.visual and entity.character then
        local body = air.character.body(entity.character)
        local feet = air.character.position(entity.character) - air.physics.position(body)
        air.scene.follow(entity.visual, body, feet)
    end
end

local Components: { [string]: World.Component } = {
    body = {
        added = function(body, entity)
            air.physics.setOwner(body, entity.id)
            follow(entity)
        end,
        removed = function(body)
            if air.physics.exists(body) then
                air.physics.destroy(body)
            end
        end,
    },
    character = {
        added = function(character, entity)
            air.character.setOwner(character, entity.id)
            follow(entity)
        end,
        removed = function(character)
            if air.character.exists(character) then
                air.character.destroy(character)
            end
        end,
    },
    visual = {
        added = function(_, entity)
            follow(entity)
        end,
        removed = function(visual)
            if air.scene.isShown(visual) then
                air.scene.hide(visual)
            end
        end,
    },
    voice = {
        removed = function(voice)
            air.audio.stop(voice)
        end,
    },
}

return Components
