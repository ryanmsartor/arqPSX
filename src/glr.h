/* Copyright (c) 2026 Magnominus
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 *
 * The GPU renderer. It does the PlayStation GPU's drawing on the host GPU with Arqulators' gfx (Vulkan or
 * GL), into a VRAM image scale times VRAM's size, and makes the picture from that. The VRAM the emulation
 * uses (its reads, the CPU's view) is still the software renderer's, so the emulation runs the same with
 * either renderer. */
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "gfx.h"

struct Glr;

// Creates the renderer on a gfx device. Use it only from the thread that uses the device. Returns NULL on
// failure, with the reason in error.
struct Glr* glrCreate(GfxDevice* device, int scale, char* error, size_t errorSize);
void glrDestroy(struct Glr*);
GfxDevice* glrDevice(struct Glr*);

// What the primitives are drawn with: the GPU's settings when each is drawn.
struct GlrState {
	int32_t clipX0, clipY0, clipX1, clipY1;
	uint32_t texPageX, texPageY, texMode;  // texMode 0-2 (4-bit, 8-bit, 15-bit)
	uint32_t tww, twh, twx, twy;
	bool maskSet, maskEval, dither;
	int blend;  // -1 opaque, 0-3 semi-transparent
	uint32_t clut;  // the command's CLUT field
	int skip;  // lines not drawn (480i, the field shown): -1 none, 0 even, 1 odd
};

// An interpolated value (texture u, v; red, green, blue) as the GPU steps it: at VRAM pixel (x, y) it
// is base + dx * x + dy * y (modulo 2^32), the value in the top 8 bits.
struct GlrPlane {
	uint32_t base, dx, dy;
};

struct GlrVertex {
	int32_t x, y;
	uint32_t r, g, b;
};

// PGXP's vertices: sub-pixel positions, texture coordinates and colors (0-255), with w for perspective
// (1: affine).
struct GlrPrecise {
	float x[3], y[3], w[3], u[3], v[3], rgb[3][3];
	bool perspective;  // drawn in perspective by w
	bool depth;  // w gives its depth (the PGXP depth buffer)
};

// planes: u, v, red, green, blue; uvRect: the texture coordinates' bounds (u, v, then u, v). With
// precise, the triangle is drawn at its vertices and its texture coordinates and colors interpolated
// from them.
void glrTriangle(struct Glr*, const struct GlrState*, const int32_t xy[3][2], const struct GlrPlane planes[5], const int32_t uvRect[4],
                 bool textured, bool raw, bool dither, const struct GlrPrecise* precise);
void glrSprite(struct Glr*, const struct GlrState*, int32_t x, int32_t y, int32_t w, int32_t h, uint32_t u, uint32_t v,
               uint32_t color, bool flipX, bool flipY, bool textured, bool raw);
void glrLine(struct Glr*, const struct GlrState*, const struct GlrVertex v[2], bool dither);
void glrFill(struct Glr*, int32_t x, int32_t y, int32_t w, int32_t h, uint32_t color, int skip);
void glrCopy(struct Glr*, int32_t sx, int32_t sy, int32_t dx, int32_t dy, int32_t w, int32_t h, bool maskSet, bool maskEval);
// Uploads a rectangle of VRAM words the CPU wrote (vram is 1024 wide). The rectangle may wrap around
// VRAM's edges. With maskEval (the transfer's mask test), pixels whose mask bit is set are left alone.
void glrUpload(struct Glr*, const uint16_t* vram, int32_t x, int32_t y, int32_t w, int32_t h, bool maskEval);
// The same for a CPU transfer that ended: with texture replacement, a replacement for its words is
// drawn over it, and with dumping, they're dumped.
void glrUploaded(struct Glr*, const uint16_t* vram, int32_t x, int32_t y, int32_t w, int32_t h, bool maskEval);
// The texture replacement and dump folders (NULL: none; the renderer keeps it).
struct Texrep;
void glrTexrep(struct Glr*, struct Texrep* t);

// Draws everything and makes the picture: VRAM's displayed area (width by height VRAM pixels from
// x, y; for 24-bit, width is in picture pixels), or black with the display off.
void glrPicture(struct Glr*, int32_t x, int32_t y, int32_t width, int32_t height, bool mode24, bool off);
// A crosshair on the picture, centred at x, y (0-1 across and down), in color (0xRRGGBB).
void glrCrosshair(struct Glr*, float x, float y, uint32_t color);
// The picture's size (0 by 0 before the first picture) and its pixels (0xRRGGBB, top row first).
void glrPictureSize(struct Glr*, int* width, int* height);
void glrReadPicture(struct Glr*, uint32_t* pixels);
// The picture as a texture (RGBA8, top row first), for a frontend to draw with or copy.
GfxTexture* glrPictureTexture(struct Glr*);
// With later set, glrPicture leaves the picture to be made where it's shown: glrPictureInto draws it
// into a target of the picture's size (RGBA8, top row first), such as a frontend's gfxVkPicture or
// gfxGlScreen target. Anything else that reads the picture makes it first. When later is off,
// glrPictureInto just copies the finished picture into the target.
void glrPictureLater(struct Glr*, bool later);
// Call when the device's GL context was used outside the renderer since it last drew, for example by a
// frontend drawing between frames. VRAM's pass starts over at the next draw, and gfx's GL backend sets up
// the state it relies on again.
void glrForget(struct Glr*);
void glrPictureInto(struct Glr*, GfxTexture* target);
#ifdef ARQPSX_DIAGNOSTICS
// Dump VRAM, composed picture, and copied output as PPM files.
void glrDiagnosticCapture(struct Glr*, GfxTexture* picture, GfxTexture* output, const uint16_t* cpuVram, unsigned frame);
#endif
// Counts of what the renderer asked of the GPU (for tests).
enum { GLR_FRAMES, GLR_FLUSHES, GLR_DRAWS, GLR_VERTICES, GLR_SYNCS, GLR_FILLS, GLR_COPIES, GLR_UPLOADS, GLR_STATS };
void glrStats(struct Glr*, uint64_t stats[GLR_STATS]);
// GPU timing for profiling, on devices with timers (caps.timers). With on, glrTiming times each frame on
// the GPU, from its first command to the end of its picture, and returns false if the device can't.
// glrGpuTime returns how many frames the GPU has finished since timing was turned on and their total
// time in nanoseconds. With wait, it waits for the GPU first.
bool glrTiming(struct Glr*, bool on);
void glrGpuTime(struct Glr*, bool wait, uint64_t* nanoseconds, uint64_t* frames);
// If the device's timers can overlap (caps.timersOverlap), glrGpuTimes also splits the GPU time by kind
// of work, in nanoseconds since timing was turned on, as of the last glrGpuTime: drawing primitives,
// bringing the sample copy up to date (and MSAA resolves), fills, copies and uploads, and the picture.
enum { GLR_TIME_DRAWS, GLR_TIME_SYNCS, GLR_TIME_WRITES, GLR_TIME_PICTURE, GLR_TIMES };
void glrGpuTimes(struct Glr*, uint64_t nanoseconds[GLR_TIMES]);
// How it draws: GLR_* together (0: as the GPU does).
enum { GLR_BILINEAR = 1, GLR_SCALED_DITHER = 2, GLR_NO_DITHER = 4, GLR_TRUE_COLOR = 8, GLR_CHROMA = 16, GLR_DOWNSAMPLE = 32, GLR_JINC2 = 64, GLR_XBR = 128, GLR_DEPTH = 256,
       GLR_MSAA_SHIFT = 9, GLR_MSAA_MASK = 3 << 9, GLR_HIGH_TEXTURES = 2048, GLR_FAST = 4096, GLR_TIGHT_PASSES = 8192, GLR_MSAA_TRANSIENT = 16384,
       GLR_WHOLE_PASSES = 32768 };  // MSAA: 2, 4 or 8 samples (1-3 << GLR_MSAA_SHIFT), or fewer if that's all the GPU has. GLR_HIGH_TEXTURES: 16-bit textures are read at scale, which keeps replaced textures' detail. GLR_FAST: colours and texture coordinates are interpolated the way the host GPU does it, not stepped the way the console does
// GLR_TIGHT_PASSES: each VRAM pass covers only the part of VRAM it draws in, not all of it, so a tiler loads
// and stores just that part. GLR_MSAA_TRANSIENT (with MSAA, and it turns on tight passes too): the
// multisampled VRAM lives for one pass and never goes to memory, because a tiler keeps it in its tiles. It is
// seeded from VRAM's image when the pass begins and resolved into it when the pass ends. An edge's samples
// are merged at that point, so blending over the edge later sees the merged color.
// Both are the default on Mali, and GLR_WHOLE_PASSES turns them off there.
void glrOptions(struct Glr*, int options);
// Where primitives are listed as they come (for tests), or NULL.
extern FILE* glrLogFile;
// On GPUs that can read what they draw over (gfxCaps' framebufferFetch), semi-transparency can be blended
// in the shader, so a semi-transparent textured primitive is drawn once instead of twice. 1 does this
// always, 0 only for mode 0 with the mask test (which the blend unit can't do), and -1 (the default)
// always on GL, where draws cost the CPU more. In CTR it made GL a bit faster and Vulkan a bit slower.
// For measuring.
extern int glrFetch;
// VRAM as drawn, at 1x (for tests).
void glrReadVram(struct Glr*, uint16_t* vram);
// Reads back just this rectangle (width up to 1024, height up to 512, wrapping round VRAM's edges) into
// the same place in vram. It serves a CPU read of VRAM while the software renderer draws nothing (GPU
// only).
void glrReadVramRect(struct Glr*, uint16_t* vram, int x, int y, int width, int height);
