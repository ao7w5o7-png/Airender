--!strict

-- What the game's entities carry and what its systems keep. A system names these types, so that the check finds a
-- misspelt field before anybody plays.

local World = require("@air/world")

export type Walker = World.Entity & { walker: boolean, character: Character }
export type Coin = World.Entity & { coin: boolean, body: Body }
export type Thing = World.Entity & { walker: boolean?, coin: boolean? }

-- world.state.course: how it stands.
export type Course = { coins: number, won: boolean, lost: boolean }

return {}
