#pragma once

// The engine's modules for scripts, one function for each file that binds some (Session.h: AddModules).

namespace air::script
{
class Api;
}

namespace air::gameplay
{

void AddPhysicsModules(script::Api& api); // air.physics, air.character, air.rotation
void AddStageModules(script::Api& api);   // air.scene, air.audio, air.input
void AddTestingModule(script::Api& api);  // air.testing

} // namespace air::gameplay
