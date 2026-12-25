#pragma once

// The editor's Particles window (docs/playbooks/particles.md): the scene's emitters with how many live, every value of
// an emitter, a force or a gas edited while it runs, effect files (renderer/ParticleFiles.h) added ahead of the camera
// and removed again, loaded again when they change on disk, and the scene's particles saved to one.

#include "air/renderer/ParticleFiles.h"
#include "air/renderer/Scene.h"

#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace air::editor
{

class ParticlePanel
{
public:
    // How the panel reaches the editor's scene.
    struct Host
    {
        std::function<renderer::Scene*()> scene;
        // Makes the scene again from this description (an effect brought meshes or materials), keeping the view.
        std::function<void(renderer::SceneDesc)> rebuild;
    };
    explicit ParticlePanel(Host host) : mHost(std::move(host)) {}

    // The window. `eye`, `forward`: the camera's, in the description's coordinates.
    void Build(bool* open, renderer::float3 eye, renderer::float3 forward);
    // Loads changed effect files again, looking every half second.
    void Poll(float deltaSeconds);
    // Before a scene is made of `desc`: another scene forgets the effects, the same one loaded again keeps them and the
    // values as edited.
    void OnSceneLoad(renderer::SceneDesc& desc, bool sameScene);

    // What the window's controls do. False with Status() saying why, the scene as it was: values that would stop a
    // Scene (Validate) never reach one.
    bool AddFile(const std::filesystem::path& file, const renderer::ParticlePose& pose);
    bool AddGas(renderer::float3 position); // a box of it with a source of smoke in it
    bool RemoveEffect(size_t index);        // of those added here, in their order
    bool SetParticles(const renderer::Particles& particles);
    // Meshes and materials that files brought are written as these files had them. Emitters no file can hold are left
    // out, and named in Status().
    bool Save(const std::filesystem::path& file);
    const std::string& Status() const { return mStatus; }

private:
    // What a file described and placing it made: its numbers in the scene (-1: it made none).
    struct Made
    {
        renderer::ParticleAsset asset; // its files with their folder
        i32 mesh = -1;
        i32 material = -1;
    };
    struct Effect
    {
        std::filesystem::path path; // of its file, or what made it (`time`: zero)
        std::filesystem::file_time_type time{};
        renderer::ParticleFile file; // as last read
        renderer::ParticlePose pose;
        renderer::PlacedParticles placed;
    };

    bool Add(Effect effect);
    void Follow(size_t index, const renderer::PlacedParticles& before, const renderer::PlacedParticles& now);
    // `made`: takes what the scene did not have from a file yet.
    bool Place(Effect& effect, renderer::SceneDesc& desc, std::vector<Made>& made);
    void Reload(Effect& effect);
    const Made* MadeMesh(u32 mesh) const; // null: the scene's own
    const Made* MadeMaterial(i32 material) const;
    std::string WhyNotWritten(const renderer::ParticleEmitter& emitter) const; // empty: a file can hold it
    void Apply(renderer::SceneDesc desc);
    bool Fail(std::string what);
    void BuildEmitters(const renderer::Scene& scene, std::optional<renderer::Particles>& changed);
    void BuildForces(const renderer::Scene& scene, std::optional<renderer::Particles>& changed);
    void BuildGases(const renderer::Scene& scene, std::optional<renderer::Particles>& changed);
    void BuildEffects();

    Host mHost;
    std::vector<Effect> mEffects;
    std::vector<Made> mMade; // by the effects in this scene, those taken out since included: what they made stays
    bool mEdited = false;    // values were changed here: they survive loading the same scene again
    std::string mStatus;
    float mTimer = 0.0f;
    char mAddPath[512] = {};
    char mSavePath[512] = "out/particles.json";
    float mDistance = 3.0f;
    float mYaw = 0.0f;
    float mScale = 1.0f;
};

} // namespace air::editor
