#pragma once

// Particle effects as JSON files, and placing one into a scene (docs/playbooks/particles.md).
//
// A file is {"emitters": [...], "forces": [...], "gases": [...]}. Keys are the field names of ParticleEmitter,
// ParticleForce and ParticleGas, what is left out keeps its default, and writing leaves out what is at its default.
// Enums go by lower case names. A range is a number or [min, max]; a curve a number or [[at, value], ...]; colours
// [r, g, b] or [[at, r, g, b], ...] (linear). `parent` and `hitEmitter` name an emitter of the file, `gas` one of its
// gases. Where an emitter wears a picture or a body that the scene does not have, the file names it (ParticleAsset) in
// place of the scene's numbers.
//
// The fields of each struct are listed once (VisitParticleFields, ParticleFiles.cpp): reading, writing, scaling and
// the editor's panel are visitors of that list, so a new field is one line there.

#include "air/renderer/SceneDesc.h"

#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace air::renderer
{

// What a field is measured in: how it changes when an effect is scaled by s. Lengths grow by s and times by sqrt(s),
// so that gravity stays what it is: an effect twice the size moves as a fire twice the size does, flickering more
// slowly, with as many particles as before.
enum class ParticleUnit : u8
{
    None, // and accelerations
    Length,
    PerLength,
    Time,
    PerTime,
    Speed,
    Area,
    VolumePerTime // per second over a volume: what a particle brings into a gas
};

class ParticleFieldVisitor
{
public:
    virtual ~ParticleFieldVisitor() = default;
    virtual void Field(const char* key, bool& value) = 0;
    virtual void Field(const char* key, u32& value) = 0;
    virtual void Field(const char* key, float& value, ParticleUnit unit) = 0;
    virtual void Field(const char* key, float3& value, ParticleUnit unit) = 0;
    virtual void Field(const char* key, std::string& value) = 0;
    virtual void Field(const char* key, ParticleRange& value, ParticleUnit unit) = 0;
    virtual void Field(const char* key, ParticleCurve& value) = 0;
    virtual void Field(const char* key, ParticleColors& value) = 0;
    virtual void Field(const char* key, std::vector<ParticleBurst>& value) = 0;
    virtual void Field(const char* key, std::vector<ParticleMesh>& value) = 0;
    virtual void Field(const char* key, std::vector<u32>& value) = 0;
    virtual void Field(const char* key, std::vector<float>& value, ParticleUnit unit) = 0;
    // An enum, as the number of its name.
    virtual void Choice(const char* key, u8& value, std::span<const char* const> names) = 0;
    virtual void Emitter(const char* key, i32& index) = 0; // of Particles::emitters, -1: none
    virtual void Gas(const char* key, i32& index) = 0;     // of Particles::gases, -1: none
    virtual void Index(const char* key, i32& index) = 0;   // of something of the scene's (a material), -1: none
};

// Every field, in the order files are written.
void VisitParticleFields(ParticleEmitter& emitter, ParticleFieldVisitor& visitor);
void VisitParticleFields(ParticleForce& force, ParticleFieldVisitor& visitor);
void VisitParticleFields(ParticleGas& gas, ParticleFieldVisitor& visitor);
void VisitParticleFields(ParticleBurst& burst, ParticleFieldVisitor& visitor);
void VisitParticleFields(ParticleMesh& mesh, ParticleFieldVisitor& visitor);

// A body a file describes: the mesh is made when the effect is placed, its middle at the origin.
enum class ParticleSolid : u8
{
    None,
    Box,    // size: its half sides
    Sphere, // size.x: its radius
    Quad    // size.x, size.z: its half sides, in the x-z plane (a plate: a leaf, a sheet)
};

// What a file names for an emitter in place of the scene's numbers: the pictures it wears, or a body of its own.
struct ParticleAsset
{
    u32 emitter = 0;
    i32 mesh = -1; // -1: the emitter's material (look Image); else the entry of ParticleEmitter::meshes it makes
    std::string image, normalMap; // files, relative to the effect's (glTF's convention for the normals), UTF-8
    ParticleSolid solid = ParticleSolid::None; // None: the entry's mesh is the scene's own
    float3 size{};
    float3 color{1.0f, 1.0f, 1.0f}; // the body's base colour, roughness and metallic
    float roughness = 0.8f;
    float metallic = 0.0f;
    bool makesMaterial = true; // of colour, roughness, metallic and pictures; false: the entry's is the scene's own
    bool operator==(const ParticleAsset&) const = default;
};

struct ParticleFile
{
    Particles particles;
    std::vector<ParticleAsset> assets;
    bool operator==(const ParticleFile&) const = default;
};

// Text to particles and back. On a mistake nullopt, with `error` naming the emitter, the key and what is wrong. The
// values themselves are judged where the effect meets a scene (ValidateParticles).
std::optional<ParticleFile> ParseParticleFile(std::string_view text, std::string* error);
std::string WriteParticleFile(const ParticleFile& file);
std::optional<ParticleFile> LoadParticleFile(const std::filesystem::path& path, std::string* error);
bool SaveParticleFile(const std::filesystem::path& path, const ParticleFile& file, std::string* error);

// Where an effect goes: its origin at `position`, turned by `yaw` degrees about +y and `scale` times the size. The box
// of a gas stays along the axes: turned by more than 45 degrees, its two sides change places. An emitter that follows
// the camera (ParticleEmitter::around) does so from wherever it is placed: only its offset is turned and scaled.
struct ParticlePose
{
    float3 position{};
    float yaw = 0.0f;
    float scale = 1.0f;
    bool operator==(const ParticlePose&) const = default;
};
Particles PoseParticles(const Particles& particles, const ParticlePose& pose);

// "FILE[@X,Y,Z[,YAW[,SCALE]]]", as a command line names a file and its place (the scene's origin by default).
struct ParticleSpec
{
    std::string file; // UTF-8, where `spec` is (PathFromUtf8, SceneFiles.h)
    ParticlePose pose;
};
std::optional<ParticleSpec> ParseParticleSpec(std::string_view spec);

// What placing added to a scene.
struct PlacedParticles
{
    u32 firstEmitter = 0, emitterCount = 0;
    u32 firstForce = 0, forceCount = 0;
    u32 firstGas = 0, gasCount = 0;
    std::vector<ParticleAsset> assets; // of the scene's emitters now, their files with their folder
};

// Adds the effect to the scene: its emitters, forces and gases after the scene's, posed, the emitters' names made
// unique, parents, hit emitters and gases renumbered. The pictures and bodies it names (`folder`: where their files
// are) become materials and meshes of the scene, one of each however often it is placed. Numbers in the file for
// materials and meshes are the scene's own. nullopt with `error`, the scene as it was, when a file is missing or the
// scene would not be valid with it (Validate, which reads all of the scene).
std::optional<PlacedParticles> PlaceParticles(SceneDesc& scene, const ParticleFile& file,
                                              const std::filesystem::path& folder, const ParticlePose& pose,
                                              std::string* error);
// LoadParticleFile and PlaceParticles.
std::optional<PlacedParticles> AddParticleFile(SceneDesc& scene, const std::filesystem::path& path,
                                               const ParticlePose& pose, std::string* error);

} // namespace air::renderer
