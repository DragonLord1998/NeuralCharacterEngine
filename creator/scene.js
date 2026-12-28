// What every drawing program gets to know about the picture.
export const SCENE = /* wgsl */`
struct Scene {
  view: mat4x4f, light: mat4x4f, eye: vec4f, sun: vec4f, slide: vec4f,
  spots: array<vec4f, 2>,   // centre on the average body; w: 1 when in use
  mark: vec4f,              // reach, strength, kind (0 none, 1 reach, 2 joints, 3 ring only)
  fill: vec4f, back: vec4f, // fill.w: how clearly softness shows
  tune: vec4f,              // skin: brown, blood, shine, pores
  iris: vec4f,
  gaze: vec4f,              // where she looks, to her left and up; z: how far the mouth is open
}
@group(0) @binding(0) var<uniform> scene: Scene;
`;
