#pragma once

// A plant model's motion and levels of detail (docs/architecture.md §8.42), made offline from its PlantModel.
//
// Motion: the wind turns every bone about its joint, a bend towards the wind and a sway about it (shader/ForestShared.h
// evaluates it; stateless: a function of time, the plant's place and the bone). How far a bone may turn
// (PlantBoneMotion::maxAngle) follows from its proportions: a long thin branch bends further and sways faster than a
// thick short one. A bone moves its own geometry and, composed along the chain, its descendants'.
//
// Motion groups: bones whose motion relative to their parent no one can see at a distance move with it, rigidly; the
// merge schedule (PlantMergeSchedule) merges them one at a time, the merge whose frozen motion is smallest first. A
// merged bone's geometry then misses its arc: as far as its points would have moved, the sum along the chain of each
// frozen bone's largest angle times the point's distance from that bone's joint. A level of detail takes every merge
// whose arc is below its motion error, which its distance allows (PlantLodErrors); the last takes them all, and the
// plant moves as one.
//
// Levels (MakePlantLods): the model itself nearest (every twig an instance of its template, every bone's branches a
// mesh: ForestPack.h), then levels whose geometric error doubles from settings.firstError, each a mesh per motion group
// and material at rest: the twigs' templates replaced by their cards (PlantCards.h; boxes of the error times
// settings.ommScale), branches thicker than the error simplified to it, thinner ones made cards too; and last the
// plant's bounds cards (three, MakePlantBoundsCards), once it is a few dozen pixels tall. The card triangles of a level
// share their micromaps and records with every twig of their template, and the levels share them where a template's
// cards come out the same.

#include "air/core/Types.h"
#include "air/renderer/PlantCards.h"
#include "air/renderer/PlantModel.h"
#include "air/renderer/shader/HlslCompat.h"
#include "air/renderer/shader/SceneShared.h"

#include <vector>

namespace air::renderer
{

// What the skeleton's bones hold and how they move.
struct PlantBoneMotion
{
    float length = 0.0f;    // metres, start to end
    float radius = 0.0f;    // metres: its branches' typical distance from its axis (inherited where it has none)
    float reach = 0.0f;     // metres: the farthest point of its geometry and its descendants' from its joint
    float mass = 0.0f;      // its geometry's area and its descendants' (square metres), for a group's mean motion
    float maxAngle = 0.0f;  // radians: how far the strongest wind turns it relative to its parent
    float frequency = 0.0f; // its sway's, Hz
    u32 depth = 0;          // bones between it and its root
    u32 limb = 0;           // the first bone of its limb, whose sway it shares (AnalyzePlantBones)
};

// Per bone of `model`, in its order. The export cuts a branch into bones of a metre or two: a bone that starts at its
// parent's end and points the way it does continues it, and such a chain, a limb (a trunk, a branch), bends as one. Its
// slenderness (its length over its first bone's radius) gives the angle the strongest wind turns it by, which its bones
// share by their lengths, and its stiffness its frequency, at which they sway together (with its first bone's phases).
std::vector<PlantBoneMotion> AnalyzePlantBones(const PlantModel& model);

// The merges of the plant's bones into motion groups, in the order of their arcs (metres, non-decreasing): merge i
// joins bone `bones[i]`'s group to its parent's.
struct PlantMergeSchedule
{
    std::vector<u32> bones;
    std::vector<float> arcs;
    float frozenArc = 0.0f; // the plant's as one rigid body: the last merge's (0 for a single bone)

    // The motion groups after every merge whose arc is at most `arc`: per bone, its group's root bone (the group moves
    // as its root does).
    std::vector<u32> GroupRoots(const PlantModel& model, float arc) const;
};
PlantMergeSchedule MakePlantMergeSchedule(const PlantModel& model, const std::vector<PlantBoneMotion>& motion);

// Distances at which a level of detail's errors stop showing (docs/architecture.md §8.42, from the reference's notes):
// an error of e metres on a plant of scale s is below `pixels` pixels from e * s * PixelDistance(pixels) on.
struct PlantLodErrors
{
    float viewportHeight = 1440.0f; // the render height the levels are chosen for
    float verticalFov = 1.0471976f; // radians
    float geometryPixels = 1.0f;    // geometric error, pixels
    float motionPixels = 4.5f;      // missing motion (an arc), pixels: motion shows less than shape
    float PixelDistance(float pixels) const;
    // The arc that shows as much as geometric error `error` does.
    float MotionErrorFor(float error) const;
};

struct PlantLodSettings
{
    PlantLodErrors errors;
    float firstError = 0.04f; // the first level's geometric error, metres (a plant of scale 1)
    float ommScale = 10.0f;   // a level's card boxes are its error times this
    u32 levels = 5;           // before the bounds cards; each doubles the error
    u32 micromapLevel = 5;    // a card box spans ten pixels where its level starts: a micro-triangle a third of one
    u32 fragmentLevel = 3;    // and a fragment a pixel or so
    float farPixels = 32.0f;  // the bounds cards from where the plant is this many pixels tall: their fragments a
                              // pixel or so there, their micromaps two levels finer
    PlantBoundsCards boundsCards = PlantBoundsCards::Upright;
};

// PlantLodPart::material of a part of card triangles.
inline constexpr u32 kPlantCardPart = ~0u;

// The geometry of a motion group at a level in one of the model's materials, or its card triangles (kPlantCardPart),
// at rest in the plant's space: it moves as its group's root. Card triangles (three vertices each) carry
// gpu::kPlantCardMarker in v and their card triangle in PlantLods::cards in u; their records name the model's material
// each fragment shows.
struct PlantLodPart
{
    u32 group = 0;    // in its level's groupRoots
    u32 material = 0; // the model's, or kPlantCardPart
    std::vector<gpu::Vertex> vertices;
    std::vector<u32> indices;
    u32 cardTriangles = 0;
};

struct PlantLodLevel
{
    float error = 0.0f;          // geometric, metres (a plant of scale 1)
    float arc = 0.0f;            // the motion it leaves out, metres
    float distance = 0.0f;       // from which it is drawn (a plant of scale 1)
    bool bounds = false;         // the bounds cards
    std::vector<u32> groupRoots; // per motion group, its root bone
    std::vector<PlantLodPart> parts;
    u64 Triangles() const;
    u64 CardTriangles() const;
};

struct PlantLods
{
    std::vector<PlantBoneMotion> motion;
    PlantMergeSchedule schedule;
    std::vector<PlantLodLevel> levels; // nearest first, after the model itself; the last the bounds cards, rigid
    PlantCards cards;                  // what the card triangles of every level are (the model's materials: at most 15)
    float height = 0.0f;               // the model's bounds', metres
};

PlantLods MakePlantLods(const PlantModel& model, const PlantLodSettings& settings = {});

} // namespace air::renderer
