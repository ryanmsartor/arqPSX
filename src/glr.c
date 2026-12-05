/* Copyright (c) 2026 Magnominus
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */
#include "glr.h"
#include "gfx-gl.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "texrep.h"

#include "blit.frag.h"
#include "blit.vert.h"
#include "draw.frag.h"
#include "draw.vert.h"
#include "fetch_draw.frag.h"

// A vertex: position in 1/16 VRAM pixels; the texture's page, CLUT and window (u and v: mask |
// offset << 5); flags; and the primitive's planes (u, v, red, green, blue: bases, then x steps, then
// y steps), the same at every vertex. The first 16 bytes are draw.vert's a_head.
struct Vertex {
	int16_t x, y;
	uint16_t page, clut, winU, winV;
	uint32_t flags;
	uint32_t plane[16];
	// For PGXP: the bounds of the triangle's texture coordinates, u, v and w at the vertex, and its color
	float bounds[4], uvw[3], rgb[3];
};

// F_WRAP: drawn 512 lines up, where VRAM's lines from 512 on really are (VRAM's top again). F_ODD_U: an
// unflipped rectangle starting at an odd U, whose texels that start a cache block are read from the texel
// before. F_LINE: a line at 1x, drawing just the pixels the GPU steps to (glrLine). F_X11, F_Y11: drawn
// 2048 pixels right of or below where it is (left of or above -1024), because the GPU's 11-bit coordinates
// wrap. With the fetch program, F_FETCH blends semi-transparency in mode (flags >> F_MODE_SHIFT) & 3 in
// the shader, and F_CHECK does the mask test there.
enum { F_TEXTURED = 1, F_RAW = 2, F_DITHER = 4, F_MASK = 8, F_OPAQUE_TEXELS = 16, F_SEMI_TEXELS = 32, F_SCALED = 64, F_SKIP = 128, F_SKIP_ODD = 256, F_QUARTER = 512,
       F_PRECISE = 1024, F_PERSPECTIVE = 2048, F_DEPTH = 4096, F_WRAP = 8192, F_ODD_U = 16384, F_LINE = 32768, F_X11 = 65536, F_Y11 = 131072,
       F_FETCH = 262144, F_MODE_SHIFT = 19, F_CHECK = 2097152 };
// Blending: none, the four semi-transparent modes, keeping masked pixels (the mask test without
// semi-transparency), the modes with the mask test (BLEND_MASKED + mode, except mode 0), and none with
// the fetch program, which does its own blending and mask test.
enum { BLEND_NONE = -1, BLEND_KEEP_MASKED = 4, BLEND_MASKED = 5, BLEND_FETCH = 16 };

// depth: what a run does with the PGXP depth buffer (DEPTH_*)
enum { DEPTH_FAR, DEPTH_TEST_WRITE, DEPTH_TEST };
struct Run {
	int first, count, blend, depth, kind;
	int32_t clip[4];
};

enum { VERTICES = 65536, RUNS = 4096, TILE_W = 64, TILE_H = 16 };
// blit.frag's kinds
enum { BLIT_WORDS, BLIT_COPY, BLIT_PICTURE15, BLIT_PICTURE24, BLIT_CHROMA, BLIT_DOWNSAMPLE, BLIT_REPLACEMENT, BLIT_VRAM1X };
// The options draw.frag is specialized for. The renderer handles the rest itself.
enum { DRAW_OPTIONS = GLR_BILINEAR | GLR_SCALED_DITHER | GLR_NO_DITHER | GLR_TRUE_COLOR | GLR_JINC2 | GLR_XBR | GLR_HIGH_TEXTURES };

// blit.frag's push constants
struct BlitConstants {
	int32_t rect[4];
	int32_t mask;
};

// VRAM's 5-bit channels are kept as value * 8 in 8 bits, as the picture shows them: blending such
// values (halves, sums, differences, quarters) gives the GPU's results. Colors go out a quarter step
// over, so a conversion to 8 bits that truncates lands on the same value, and two steps over where
// they are halved by the blend constant, which drivers keep in 8 bits (127 or 128 / 255).
//
// VRAM's image (target) is drawn in one pass that stays open across batches, fills and copies. gfx ends
// it briefly for work that can't be in a pass (bringing the sample copy up to date, uploads at 1x), so a
// tiler loads and stores the image as few times as possible. The picture is made in a separate pass.
struct Glr {
	GfxDevice* device;
	int scale;
	// VRAM's image, the copy that textures are read from, the CPU's words on their way up (VRAM's size
	// at 1x), and VRAM at 1x for reading it back
	GfxTexture *target, *sample, *words, *vram1x;
	// With MSAA, drawing goes into a multisampled VRAM (msaa) instead, which is resolved into the target
	// before anything reads the target. unresolved has the tiles drawn since the last resolve, and
	// samples is the sample count (1 for none).
	GfxTexture* msaa;
	uint32_t unresolved[512 / TILE_H];
	int samples;
	// Tight passes (GLR_TIGHT_PASSES) and transient MSAA (GLR_MSAA_TRANSIENT, with msaa). area is the open
	// pass's area in VRAM pixels (x0, y0, x1, y1).
	bool tight, transient;
	int32_t area[4];
	// Mali keeps a pass's targets in its tiles, so tight passes and transient MSAA are on there unless
	// GLR_WHOLE_PASSES says otherwise.
	bool mali;
	GfxTexture* depth;  // the PGXP depth buffer at scale, with the draw target's sample count (NULL: none)
	int32_t depthClip[4];  // the drawing area its depth is for. A new area starts with no depth
	bool passOpen;
	// Texture replacement: the folders, and the replacements made into textures (most recent first)
	struct Texrep* texrep;
	struct { uint64_t hash; int32_t w, h; GfxTexture* texture; bool filtered; } replaced[64];
	int replacedCount;
	GfxTexture *picture, *full;  // full: the picture at scale for downsampling, before it's averaged down
	int pictureW, pictureH, fullW, fullH;
	GfxProgram *draw, *blit;
	// draw.frag built to read VRAM's image where it draws (framebuffer fetch), on GPUs that can. It's used
	// for semi-transparency mode 0 with the mask test, which the blend unit can't do, and with fetchAll
	// (glrFetch) for all semi-transparency. Never with MSAA.
	GfxProgram* fetch;
	bool fetchAll;
	GfxReadback* readback;
	size_t readbackSize;
	// The picture made where the frontend asks for it (glrPictureInto): the last one's place and kind,
	// until it's made
	bool later, pending;
	int32_t pictureX, pictureY;
	bool picture24, pictureOff;
	int options;  // GLR_* for the drawing
	struct Vertex* vertices;
	int vertexCount;
	uint32_t* staging;  // CPU words on their way up, in VRAM's colors
	struct Run runs[RUNS];
	int runCount;
	// VRAM tiles drawn since the sample copy was made
	uint32_t dirty[512 / TILE_H];
	uint64_t stats[GLR_STATS];
	// GPU time (glrTiming): a timer from each frame's first command to the end of its picture, and how
	// many frames the GPU has finished and their total time
	GfxTimer* timer;
	bool timing, timingOpen;
	uint64_t nanoseconds, frames;
	// Time for each kind of work (GLR_TIME_*), where timers can overlap
	GfxTimer* parts[GLR_TIMES];
	uint64_t partNanoseconds[GLR_TIMES];
};

static GfxTexture* makeTexture(struct Glr* r, int w, int h, enum GfxFormat format, unsigned usage) {
	return gfxCreateTexture(r->device, &(struct GfxTextureInfo) { w, h, format, usage, 1 });
}

static void prepareDraws(struct Glr* r);

struct Glr* glrCreate(GfxDevice* device, int scale, char* error, size_t errorSize) {
	struct Glr* r = calloc(1, sizeof *r);
	if (!r) return NULL;
	r->device = device;
	r->mali = strstr(gfxCaps(device)->renderer, "Mali") != NULL;
	r->tight = r->mali;
	r->scale = scale < 1 ? 1 : scale > 16 ? 16 : scale;
	r->vertices = malloc(VERTICES * sizeof *r->vertices);
	r->staging = malloc(1024 * 512 * 4);
	if (!r->vertices || !r->staging) {
		snprintf(error, errorSize, "out of memory");
		glrDestroy(r);
		return NULL;
	}
	r->draw = gfxCreateProgram(device, &(struct GfxProgramInfo) { .vertex = GFX_CODE(draw_vert), .fragment = GFX_CODE(draw_frag),
	                                                             .bindings = { [0] = GFX_BIND_TEXTURE }, .specs = 3, .name = "arqPSX's draw" });
	r->blit = r->draw ? gfxCreateProgram(device, &(struct GfxProgramInfo) { .vertex = GFX_CODE(blit_vert), .fragment = GFX_CODE(blit_frag),
	                                                                       .bindings = { [0] = GFX_BIND_TEXTURE, [1] = GFX_BIND_TEXTURE },
	                                                                       .constantBytes = sizeof(struct BlitConstants), .specs = 2,
	                                                                       .name = "arqPSX's blit" })
	                  : NULL;
	r->fetchAll = glrFetch < 0 ? gfxCaps(device)->gl : glrFetch > 0;
	if (r->blit && gfxCaps(device)->framebufferFetch) {
		r->fetch = gfxCreateProgram(device, &(struct GfxProgramInfo) { .vertex = GFX_CODE(draw_vert), .fragment = GFX_CODE(fetch_draw_frag),
		                                                              .bindings = { [0] = GFX_BIND_TEXTURE, [1] = GFX_BIND_TARGET }, .specs = 3,
		                                                              .name = "arqPSX's draw, reading VRAM" });
	}
	int w = 1024 * r->scale, h = 512 * r->scale;
	if (r->blit) {
		r->target = makeTexture(r, w, h, GFX_FORMAT_RGBA8, GFX_TEXTURE_TARGET | GFX_TEXTURE_SAMPLED | (r->fetch ? GFX_TEXTURE_FETCHED : 0));
		r->sample = r->target ? makeTexture(r, w, h, GFX_FORMAT_RGBA8, GFX_TEXTURE_SAMPLED) : NULL;
		r->words = r->sample ? makeTexture(r, 1024, 512, GFX_FORMAT_RGBA8, GFX_TEXTURE_SAMPLED) : NULL;
	}
	if (!r->words) {
		snprintf(error, errorSize, "%s", gfxError(device));
		glrDestroy(r);
		return NULL;
	}
	prepareDraws(r);
	return r;
}

void glrDestroy(struct Glr* r) {
	if (!r) return;
	GfxDevice* d = r->device;
	if (r->passOpen) gfxEndPass(d);
	GfxTexture* textures[] = { r->target, r->sample, r->words, r->vram1x, r->msaa, r->depth, r->picture, r->full };
	for (size_t i = 0; i < sizeof textures / sizeof *textures; i++) {
		if (textures[i]) gfxDestroyTexture(d, textures[i]);
	}
	for (int i = 0; i < r->replacedCount; i++) gfxDestroyTexture(d, r->replaced[i].texture);
	if (r->draw) gfxDestroyProgram(d, r->draw);
	if (r->fetch) gfxDestroyProgram(d, r->fetch);
	if (r->blit) gfxDestroyProgram(d, r->blit);
	if (r->readback) gfxDestroyReadback(d, r->readback);
	if (r->timer) gfxDestroyTimer(d, r->timer);
	for (int k = 0; k < GLR_TIMES; k++) {
		if (r->parts[k]) gfxDestroyTimer(d, r->parts[k]);
	}
	texrepDestroy(r->texrep);
	free(r->vertices);
	free(r->staging);
	free(r);
}

GfxDevice* glrDevice(struct Glr* r) {
	return r->device;
}

// Starts or stops the GPU timer for a kind of work (GLR_TIME_*), when timing with timers that can overlap.
static void timed(struct Glr* r, int kind, bool start) {
	if (!r->timing || !r->parts[kind]) return;
	if (start) gfxTimerStart(r->device, r->parts[kind]);
	else gfxTimerStop(r->device, r->parts[kind]);
}

// ---- Passes and states

// Opens VRAM's pass if it isn't open, on the multisampled VRAM with MSAA and with the depth buffer if there
// is one.
static void vramPass(struct Glr* r) {
	if (r->passOpen) return;
	struct GfxPass pass = { .colors = { { r->msaa ? r->msaa : r->target, GFX_LOAD, false, { 0 } } } };
	if (r->depth) pass.depth = (struct GfxTarget) { r->depth, GFX_LOAD, false, { 0 } };
	gfxBeginPass(r->device, &pass);
	// Halves for semi-transparency mode 0
	gfxBlendColor(r->device, (const float[4]) { 0.5f, 0.5f, 0.5f, 0.5f });
	r->passOpen = true;
}

static void endPass(struct Glr* r) {
	if (!r->passOpen) return;
	gfxEndPass(r->device);
	r->passOpen = false;
}

static void useBlit(struct Glr* r, int kind, int blend, GfxTexture* source, enum GfxFilter filter);
static void blitRect(struct Glr* r, int32_t x, int32_t y, int32_t w, int32_t h, int32_t sx, int32_t sy, bool mask);

// Opens VRAM's pass so it covers at least the rectangle x0, y0 to x1, y1 (VRAM pixels). With tight passes,
// a pass works in one area of VRAM and a tiler loads and stores only that area. A rectangle outside it ends
// the pass, and the next pass covers both, in whole tiles. With transient MSAA the multisampled VRAM lasts
// for the pass. It's seeded from VRAM's image when the pass begins and resolved into the image when the
// pass ends. The seeding goes through the sample copy, because the pass can't read the image it resolves
// into.
static void vramPassOver(struct Glr* r, int32_t x0, int32_t y0, int32_t x1, int32_t y1) {
	if (!r->tight) {
		vramPass(r);
		return;
	}
	x0 = x0 < 0 ? 0 : x0, y0 = y0 < 0 ? 0 : y0, x1 = x1 > 1024 ? 1024 : x1, y1 = y1 > 512 ? 512 : y1;
	if (x1 <= x0 || y1 <= y0) x0 = y0 = 0, x1 = 1024, y1 = 512;
	if (r->passOpen) {
		int32_t const* a = r->area;
		if (x0 >= a[0] && y0 >= a[1] && x1 <= a[2] && y1 <= a[3]) return;
		x0 = x0 < a[0] ? x0 : a[0], y0 = y0 < a[1] ? y0 : a[1], x1 = x1 > a[2] ? x1 : a[2], y1 = y1 > a[3] ? y1 : a[3];
		endPass(r);
	}
	x0 &= ~(TILE_W - 1), y0 &= ~(TILE_H - 1);
	x1 = (x1 + TILE_W - 1) & ~(TILE_W - 1), y1 = (y1 + TILE_H - 1) & ~(TILE_H - 1);
	int const s = r->scale;
	// Copy VRAM's image into the sample copy where the pass is. That only ever makes what textures read
	// fresher.
	if (r->transient) gfxCopyTexture(r->device, r->sample, x0 * s, y0 * s, r->target, x0 * s, y0 * s, (x1 - x0) * s, (y1 - y0) * s);
	struct GfxPass pass = { .colors = { { r->msaa ? r->msaa : r->target, r->transient ? GFX_DISCARD : GFX_LOAD, r->transient, { 0 } } } };
	if (r->transient) pass.resolves[0] = r->target;
	if (r->depth) pass.depth = (struct GfxTarget) { r->depth, GFX_LOAD, false, { 0 } };
	pass.area[0] = x0 * s, pass.area[1] = y0 * s, pass.area[2] = (x1 - x0) * s, pass.area[3] = (y1 - y0) * s;
	gfxBeginPass(r->device, &pass);
	gfxBlendColor(r->device, (const float[4]) { 0.5f, 0.5f, 0.5f, 0.5f });
	r->passOpen = true;
	r->area[0] = x0, r->area[1] = y0, r->area[2] = x1, r->area[3] = y1;
	if (r->transient) {
		useBlit(r, BLIT_COPY, BLEND_NONE, r->sample, GFX_NEAREST);
		blitRect(r, x0, y0, x1 - x0, y1 - y0, x0, y0, false);
	}
}

// vramPassOver for the rectangle around a set of pieces (from pieces()).
static void vramPassOverPieces(struct Glr* r, const int32_t p[][4], int n) {
	int32_t x0 = 1024, y0 = 512, x1 = 0, y1 = 0;
	for (int i = 0; i < n; i++) {
		x0 = p[i][0] < x0 ? p[i][0] : x0, y0 = p[i][1] < y0 ? p[i][1] : y0;
		x1 = p[i][0] + p[i][2] > x1 ? p[i][0] + p[i][2] : x1, y1 = p[i][1] + p[i][3] > y1 ? p[i][1] + p[i][3] : y1;
	}
	vramPassOver(r, x0, y0, x1, y1);
}

void glrForget(struct Glr* r) {
	endPass(r);
	if (gfxCaps(r->device)->gl) gfxGlForget(r->device);
}

static void blendState(struct GfxState* s, int blend) {
	if (blend == BLEND_NONE || blend == BLEND_FETCH) return;
	s->blend = true;
	s->colorOp = s->alphaOp = GFX_ADD;
	// The mask bit (alpha) is written as drawn, except over a kept pixel
	switch (blend) {
	case 0:
		s->colorSrc = s->colorDst = GFX_CONSTANT_COLOR;
		s->alphaSrc = GFX_ONE, s->alphaDst = GFX_ZERO;
		break;
	case 1:
	case 3:  // for 3 the shader outputs a quarter of the color
		s->colorSrc = s->colorDst = GFX_ONE;
		s->alphaSrc = GFX_ONE, s->alphaDst = GFX_ZERO;
		break;
	case 2:
		s->colorOp = GFX_REVERSE_SUBTRACT;
		s->colorSrc = s->colorDst = GFX_ONE;
		s->alphaSrc = GFX_ONE, s->alphaDst = GFX_ZERO;
		break;
	// With the mask test: what is drawn is added (subtracted) where the mask bit is clear
	case BLEND_MASKED + 1:
	case BLEND_MASKED + 3:
		s->colorSrc = s->alphaSrc = GFX_ONE_MINUS_DST_ALPHA;
		s->colorDst = s->alphaDst = GFX_ONE;
		break;
	case BLEND_MASKED + 2:
		s->colorOp = GFX_REVERSE_SUBTRACT;
		s->colorSrc = s->alphaSrc = GFX_ONE_MINUS_DST_ALPHA;
		s->colorDst = s->alphaDst = GFX_ONE;
		break;
	default:
		s->colorSrc = s->alphaSrc = GFX_ONE_MINUS_DST_ALPHA;
		s->colorDst = s->alphaDst = GFX_DST_ALPHA;
		break;
	}
}

// A batch's state: its blend and, with the depth buffer, what it does with depth.
static struct GfxState drawState(const struct Glr* r, int blend, int depth, int kind) {
	struct GfxState s = { .topology = GFX_TRIANGLES, .stride = sizeof(struct Vertex) };
	s.attributes[0] = (struct GfxVertexAttribute) { GFX_UINT4, 0, offsetof(struct Vertex, x) };
	for (int i = 0; i < 4; i++) s.attributes[1 + i] = (struct GfxVertexAttribute) { GFX_UINT4, (uint8_t) (1 + i), (uint16_t) (offsetof(struct Vertex, plane) + i * 16) };
	s.attributes[5] = (struct GfxVertexAttribute) { GFX_FLOAT4, 5, offsetof(struct Vertex, bounds) };
	s.attributes[6] = (struct GfxVertexAttribute) { GFX_FLOAT3, 6, offsetof(struct Vertex, uvw) };
	s.attributes[7] = (struct GfxVertexAttribute) { GFX_FLOAT3, 7, offsetof(struct Vertex, rgb) };
	s.specs[0] = (uint32_t) r->scale;
	s.specs[1] = (uint32_t) (r->options & DRAW_OPTIONS);
	s.specs[2] = (uint32_t) kind;
	blendState(&s, blend);
	if (r->depth) {
		// PGXP's 3D is hidden behind anything nearer. Anything else is drawn over everything and is far.
		s.depthTest = true;
		s.depthCompare = depth == DEPTH_FAR ? GFX_ALWAYS : GFX_LESS_EQUAL;
		s.depthWrite = depth != DEPTH_TEST;
	}
	return s;
}

// Asks gfx to make the draw pipelines a game will want in the background (gfxPrepare), for VRAM's pass as
// it is now. That's each kind (draw.frag's KIND) with and without PGXP's precision, plus the fetch program's,
// most drawn first. Where blending or depth isn't dynamic state in the driver, only the most drawn blends
// and depth tests are prepared, and the rest are made when first drawn. Vulkan only: on GL, preparing makes
// Mesa start compiler threads that last as long as the display, and glr's GL programs come from gfx's
// program binaries.
static void prepareDraws(struct Glr* r) {
	struct GfxCaps const* caps = gfxCaps(r->device);
	if (caps->gl) return;
	struct GfxLayout const layout = { { GFX_FORMAT_RGBA8 }, r->depth ? GFX_FORMAT_DEPTH_STENCIL : GFX_FORMAT_NONE, r->samples > 1 ? r->samples : 1 };
	// Textured 4-, 8- and 15-bit, untextured, raw textured, and a line at 1x
	static const int kinds[] = { 5, 9, 13, 0, 7, 11, 15, 32 };
	static const int blends[] = { BLEND_NONE, BLEND_KEEP_MASKED, 0, 1 };
	int const blendCount = caps->dynamicBlend ? 1 : (int) (sizeof blends / sizeof *blends);
	int const depthCount = r->depth && !caps->dynamicState ? 2 : 1;
	for (int precise = 0; precise <= 16; precise += 16) {
		for (size_t k = 0; k < sizeof kinds / sizeof *kinds; k++) {
			int const kind = kinds[k] | precise;
			if ((kind & 32) && (r->scale > 1 || precise)) continue;
			for (int depth = 0; depth < depthCount; depth++) {
				for (int b = 0; b < blendCount; b++) {
					struct GfxState const s = drawState(r, blends[b], depth, kind);
					gfxPrepare(r->device, r->draw, &s, &layout);
				}
				if (r->fetch) {
					// Semi-transparent runs test PGXP's depth but never write it
					struct GfxState const s = drawState(r, BLEND_FETCH, depth == 0 ? DEPTH_FAR : DEPTH_TEST, kind);
					gfxPrepare(r->device, r->fetch, &s, &layout);
				}
			}
		}
	}
}

// Uses the blit program for kind with blend (BLEND_NONE or BLEND_KEEP_MASKED), binding vram as its VRAM.
static void useBlit(struct Glr* r, int kind, int blend, GfxTexture* vram, enum GfxFilter filter) {
	struct GfxState s = { .topology = GFX_TRIANGLES };
	s.specs[0] = (uint32_t) r->scale;
	s.specs[1] = (uint32_t) kind;
	blendState(&s, blend);
	gfxUse(r->device, r->blit, &s);
	gfxBindTexture(r->device, 0, vram, (struct GfxSampler) { (uint8_t) filter, GFX_CLAMP, GFX_CLAMP });
	gfxBindTexture(r->device, 1, r->words, (struct GfxSampler) { 0 });
}

// Blits over the target pixels of rectangle (x, y, w, h) in VRAM pixels, from the source at sx, sy.
static void blitRect(struct Glr* r, int32_t x, int32_t y, int32_t w, int32_t h, int32_t sx, int32_t sy, bool mask) {
	GfxDevice* d = r->device;
	int s = r->scale;
	gfxViewport(d, (float) (x * s), (float) (y * s), (float) (w * s), (float) (h * s));
	gfxScissor(d, x * s, y * s, w * s, h * s);
	struct BlitConstants k = { { x * s, y * s, sx, sy }, mask };
	gfxConstants(d, &k, sizeof k);
	gfxDraw(d, 3, 0);
}

// ---- Dirty tiles: VRAM drawn since the sample copy (what textures are read from) was made.

static void markDirty(struct Glr* r, int32_t x0, int32_t y0, int32_t x1, int32_t y1) {
	if (x0 < 0) x0 = 0;
	if (y0 < 0) y0 = 0;
	if (x1 > 1024) x1 = 1024;
	if (y1 > 512) y1 = 512;
	if (x1 <= x0 || y1 <= y0) return;
	uint32_t bits = (uint32_t) ((1ull << ((x1 + TILE_W - 1) / TILE_W)) - (1ull << (x0 / TILE_W)));
	for (int32_t ty = y0 / TILE_H; ty < (y1 + TILE_H - 1) / TILE_H; ty++) {
		r->dirty[ty] |= bits;
		if (r->msaa) r->unresolved[ty] |= bits;
	}
}

// Gets the rectangle (in VRAM pixels) around a set of tiles and empties the set. Returns false if it
// was empty.
static bool tilesTaken(uint32_t tiles[512 / TILE_H], int32_t* x, int32_t* y, int32_t* w, int32_t* h) {
	int32_t x0 = 16, x1 = -1, y0 = 32, y1 = -1;
	for (int ty = 0; ty < 512 / TILE_H; ty++) {
		if (!tiles[ty]) continue;
		if (ty < y0) y0 = ty;
		y1 = ty;
		for (int tx = 0; tx < 16; tx++) {
			if (tiles[ty] >> tx & 1) {
				if (tx < x0) x0 = tx;
				if (tx > x1) x1 = tx;
			}
		}
	}
	if (y1 < 0) return false;
	memset(tiles, 0, 512 / TILE_H * sizeof *tiles);
	*x = x0 * TILE_W, *y = y0 * TILE_H, *w = (x1 + 1 - x0) * TILE_W, *h = (y1 + 1 - y0) * TILE_H;
	return true;
}

// Whether a rectangle (which may wrap around VRAM's edges) touches a dirty tile.
static bool isDirty(struct Glr* r, int32_t x, int32_t y, int32_t w, int32_t h) {
	int32_t tx0 = (x & 1023) / TILE_W, tx1 = ((x & 1023) + w - 1) / TILE_W, ty0 = (y & 511) / TILE_H, ty1 = ((y & 511) + h - 1) / TILE_H;
	for (int32_t ty = ty0; ty <= ty1; ty++) {
		uint32_t row = r->dirty[ty & (512 / TILE_H - 1)];
		if (!row) continue;
		for (int32_t tx = tx0; tx <= tx1; tx++) {
			if (row >> (tx & 15) & 1) return true;
		}
	}
	return false;
}

static void flush(struct Glr* r);
#ifdef ARQPSX_DIAGNOSTICS
static void diagnosticDump(struct Glr*, GfxTexture*, int, int, int, int, const char*);
#endif
static void depthCleared(struct Glr* r, int32_t x, int32_t y, int32_t w, int32_t h);

// With MSAA, resolves what was drawn since the last resolve into VRAM's image, before anything reads it.
static void resolve(struct Glr* r) {
	if (!r->msaa) return;
	flush(r);
	// A transient pass resolves when it ends
	if (r->transient) {
		endPass(r);
		return;
	}
	int32_t x, y, w, h, s = r->scale;
	if (!tilesTaken(r->unresolved, &x, &y, &w, &h)) return;
	timed(r, GLR_TIME_SYNCS, true);
	gfxResolveTexture(r->device, r->target, r->msaa, x * s, y * s, w * s, h * s);
	timed(r, GLR_TIME_SYNCS, false);
}

// Brings the sample copy up to date with what was drawn.
static void syncSample(struct Glr* r) {
	resolve(r);
	int32_t x, y, w, h, s = r->scale;
	if (!tilesTaken(r->dirty, &x, &y, &w, &h)) return;
	r->stats[GLR_SYNCS]++;
	timed(r, GLR_TIME_SYNCS, true);
	gfxCopyTexture(r->device, r->sample, x * s, y * s, r->target, x * s, y * s, w * s, h * s);
	timed(r, GLR_TIME_SYNCS, false);
}

static void needSample(struct Glr* r, int32_t x, int32_t y, int32_t w, int32_t h) {
	if (isDirty(r, x, y, w, h)) {
		flush(r);
		syncSample(r);
	}
}

static void flush(struct Glr* r) {
	if (!r->vertexCount) return;
	GfxDevice* d = r->device;
	int s = r->scale;
	GfxRef ref;
	size_t bytes = (size_t) r->vertexCount * sizeof(struct Vertex);
	void* at = gfxStream(d, bytes, 16, &ref);
	if (!at) {
		r->vertexCount = r->runCount = 0;
		return;
	}
	memcpy(at, r->vertices, bytes);
	int32_t x0 = 1024, y0 = 512, x1 = 0, y1 = 0;
	for (int i = 0; i < r->runCount; i++) {
		const int32_t* c = r->runs[i].clip;
		x0 = c[0] < x0 ? c[0] : x0, y0 = c[1] < y0 ? c[1] : y0, x1 = c[2] > x1 ? c[2] : x1, y1 = c[3] > y1 ? c[3] : y1;
	}
	vramPassOver(r, x0, y0, x1, y1);
	r->stats[GLR_FLUSHES]++;
	r->stats[GLR_VERTICES] += (uint64_t) r->vertexCount;
	r->stats[GLR_DRAWS] += (uint64_t) r->runCount;
	gfxViewport(d, 0, 0, (float) (1024 * s), (float) (512 * s));
	int blend = -2, depth = -1, kind = -1;
	timed(r, GLR_TIME_DRAWS, true);
	for (int i = 0; i < r->runCount; i++) {
		const struct Run* run = &r->runs[i];
		if (run->blend != blend || run->depth != depth || run->kind != kind) {
			blend = run->blend, depth = run->depth, kind = run->kind;
			struct GfxState state = drawState(r, blend, depth, kind);
			gfxUse(d, blend == BLEND_FETCH ? r->fetch : r->draw, &state);
			gfxBindTexture(d, 0, r->sample, (struct GfxSampler) { 0 });
			gfxBindVertices(d, ref);
		}
		gfxScissor(d, run->clip[0] * s, run->clip[1] * s, (run->clip[2] - run->clip[0]) * s, (run->clip[3] - run->clip[1]) * s);
		gfxDraw(d, run->count, run->first);
	}
	timed(r, GLR_TIME_DRAWS, false);
	r->vertexCount = 0;
	r->runCount = 0;
#ifdef ARQPSX_DIAGNOSTIC_PASS_BREAKS
	endPass(r);
#endif
#if defined(ARQPSX_DIAGNOSTICS) && !defined(ARQPSX_DIAGNOSTIC_PASS_BREAKS)
	// Snapshot both 320x240 display pages after each batch in the failing race window.
	if (r->stats[GLR_FRAMES] >= 3 && r->stats[GLR_FRAMES] <= 7) {
		static int diagnosticFlushFrame = -1;
		static unsigned diagnosticFlush;
		unsigned frame = (unsigned) r->stats[GLR_FRAMES];
		if (diagnosticFlushFrame != (int) frame) diagnosticFlushFrame = (int) frame, diagnosticFlush = 0;
		if (diagnosticFlush >= 128) return;
		endPass(r);
		char path[128];
		snprintf(path, sizeof path, "/tmp/arqpsx-batch-%02u-%03u-y0.ppm", frame, diagnosticFlush);
		diagnosticDump(r, r->target, 0, 0, 320, 240, path);
		snprintf(path, sizeof path, "/tmp/arqpsx-batch-%02u-%03u-y240.ppm", frame, diagnosticFlush);
		diagnosticDump(r, r->target, 0, 240, 320, 240, path);
		diagnosticFlush++;
	}
#endif
}

// Room for n vertices drawn with blend inside the clip rectangle (x0, y0, x1, y1 exclusive).
static struct Vertex* add(struct Glr* r, int n, int blend, int depth, int kind, const int32_t clip[4]) {
	if (r->vertexCount + n > VERTICES || r->runCount == RUNS) flush(r);
	struct Run* last = r->runCount ? &r->runs[r->runCount - 1] : NULL;
	if (!last || last->blend != blend || last->depth != depth || last->kind != kind || memcmp(last->clip, clip, sizeof last->clip)) {
		last = &r->runs[r->runCount++];
		last->first = r->vertexCount;
		last->count = 0;
		last->blend = blend;
		last->depth = depth;
		last->kind = kind;
		memcpy(last->clip, clip, sizeof last->clip);
	}
	last->count += n;
	struct Vertex* v = &r->vertices[r->vertexCount];
	r->vertexCount += n;
	return v;
}

FILE* glrLogFile;
int glrFetch = -1;

static void clipOf(const struct GlrState* s, int32_t clip[4]) {
	clip[0] = s->clipX0;
	clip[1] = s->clipY0;
	clip[2] = s->clipX1 + 1;
	clip[3] = s->clipY1 + 1;
}

static void texInfo(const struct GlrState* s, struct Vertex* v) {
	v->page = (uint16_t) ((s->texPageX / 64) | (s->texPageY / 256) << 4 | s->texMode << 5);
	v->clut = (uint16_t) s->clut;
	v->winU = (uint16_t) (s->tww | s->twx << 5);
	v->winV = (uint16_t) (s->twh | s->twy << 5);
}

// The texels a primitive reads (u0, v0 to u1, v1 in its page) and its CLUT are read from the sample copy:
// brought up to date first if drawn on. (One texel more each side for filtering; with a texture window,
// the page's whole width or height.)
static void needTexture(struct Glr* r, const struct GlrState* s, int32_t u0, int32_t v0, int32_t u1, int32_t v1) {
	if (s->tww) u0 = 0, u1 = 255;
	if (s->twh) v0 = 0, v1 = 255;
	int shift = s->texMode < 2 ? 2 - (int) s->texMode : 0;
	int32_t x0 = (u0 > 0 ? u0 - 1 : 0) >> shift, x1 = ((u1 < 255 ? u1 + 1 : 255) >> shift) + 1;
	int32_t y0 = v0 > 0 ? v0 - 1 : 0, y1 = (v1 < 255 ? v1 + 1 : 255) + 1;
	needSample(r, (int32_t) s->texPageX + x0, (int32_t) s->texPageY + y0, x1 - x0, y1 - y0);
	if (s->texMode < 2) needSample(r, (int32_t) (s->clut & 63) * 16, (int32_t) (s->clut >> 6) & 511, s->texMode ? 256 : 16, 1);
}

// Adds a primitive's vertices to the batch, drawn within clip, with flags added. Semi-transparent textured
// primitives go in twice: the opaque texels unblended, then the semi-transparent ones blended. Without
// semi-transparency, the mask test keeps masked pixels. With the fetch program, the shader does the
// semi-transparency and the mask test, and a textured primitive goes in once. With PGXP's depth it goes
// in twice, because only its opaque texels write depth.
static void emitIn(struct Glr* r, const struct GlrState* s, const struct Vertex* v, int n, bool textured, const int32_t clip[4], uint32_t flags) {
	// The primitive's kind (draw.frag's KIND): textured, raw, the texture's depth, PGXP, a line at 1x
	uint32_t const f = v[0].flags;
	int const kind = (textured ? 1 | ((int) s->texMode + 1) << 2 : 0) | (textured && (f & F_RAW) ? 2 : 0) | (f & F_PRECISE ? 16 : 0) | (f & F_LINE ? 32 : 0);
	int opaque = s->maskEval ? BLEND_KEEP_MASKED : BLEND_NONE;
	// For PGXP's 3D, opaque texels write their depth and blended ones only test it
	bool deep = (v[0].flags & F_DEPTH) != 0;
	int depthOpaque = deep ? DEPTH_TEST_WRITE : DEPTH_FAR, depthBlend = deep ? DEPTH_TEST : DEPTH_FAR;
	if (s->blend < 0) {
		struct Vertex* o = add(r, n, opaque, depthOpaque, kind, clip);
		memcpy(o, v, (size_t) n * sizeof *v);
		for (int i = 0; i < n; i++) o[i].flags |= flags;
		return;
	}
	if (r->fetch && !r->msaa && ((s->maskEval && s->blend == 0) || r->fetchAll)) {
		uint32_t const fetched = flags | F_FETCH | (uint32_t) s->blend << F_MODE_SHIFT | (s->maskEval ? F_CHECK : 0);
		bool const twice = textured && deep;
		if (twice) {
			struct Vertex* o = add(r, n, opaque, depthOpaque, kind, clip);
			memcpy(o, v, (size_t) n * sizeof *v);
			for (int i = 0; i < n; i++) o[i].flags |= flags | F_OPAQUE_TEXELS;
		}
		struct Vertex* t = add(r, n, BLEND_FETCH, depthBlend, kind, clip);
		memcpy(t, v, (size_t) n * sizeof *v);
		for (int i = 0; i < n; i++) t[i].flags |= fetched | (twice ? F_SEMI_TEXELS : 0);
		return;
	}
	// Without the fetch program, mode 0 with the mask test is blended without the test
	int blend = s->maskEval && s->blend ? BLEND_MASKED + s->blend : s->blend;
	uint32_t semi = flags | (uint32_t) ((textured ? F_SEMI_TEXELS : 0) | (s->blend == 0 ? F_SCALED : 0) | (s->blend == 3 ? F_QUARTER : 0));
	if (textured) {
		struct Vertex* o = add(r, n, opaque, depthOpaque, kind, clip);
		memcpy(o, v, (size_t) n * sizeof *v);
		for (int i = 0; i < n; i++) o[i].flags |= flags | F_OPAQUE_TEXELS;
	}
	struct Vertex* t = add(r, n, blend, depthBlend, kind, clip);
	memcpy(t, v, (size_t) n * sizeof *v);
	for (int i = 0; i < n; i++) t[i].flags |= semi;
}

// Draws a primitive (bounding box bx0, by0 to bx1, by1 exclusive) within the drawing area. The area's
// lines 512 to 1023 are VRAM's top lines again, so whatever falls there is drawn a second time 512 lines
// up (F_WRAP), within that part of the area.
static void emit(struct Glr* r, const struct GlrState* s, const struct Vertex* v, int n, bool textured, int32_t bx0, int32_t by0,
                 int32_t bx1, int32_t by1) {
	int32_t clip[4];
	clipOf(s, clip);
	if (glrLogFile) {
#ifdef ARQPSX_DIAGNOSTICS
		fprintf(glrLogFile, "prim frame=%llu n=%d bbox %d,%d-%d,%d flags %x blend %d maskEval %d page %d,%d mode %u clut %x win %u,%u,%u,%u clip %d,%d-%d,%d\n", (unsigned long long) r->stats[GLR_FRAMES], n, bx0, by0, bx1, by1,
#else
		fprintf(glrLogFile, "prim n=%d bbox %d,%d-%d,%d flags %x blend %d maskEval %d page %d,%d mode %u clut %x win %u,%u,%u,%u clip %d,%d-%d,%d\n", n, bx0, by0, bx1, by1,
#endif
		        v[0].flags, s->blend, s->maskEval, s->texPageX, s->texPageY, s->texMode, s->clut, s->tww, s->twh, s->twx, s->twy,
		        clip[0], clip[1], clip[2], clip[3]);
		for (int i = 0; i < n; i++) {
			fprintf(glrLogFile, "  v %d,%d planes", v[i].x / 16, v[i].y / 16);
			for (int k = 0; k < 15; k++) fprintf(glrLogFile, " %08x", v[i].plane[k]);
			fprintf(glrLogFile, "\n");
		}
	}
	if (r->depth && memcmp(clip, r->depthClip, sizeof r->depthClip)) {
		// A new drawing area (the next frame's, mostly): nothing in it is near yet
		flush(r);
		memcpy(r->depthClip, clip, sizeof r->depthClip);
		depthCleared(r, clip[0], clip[1], clip[2] - clip[0], clip[3] - clip[1]);
	}
	struct Vertex skipped[6];
	if (s->skip >= 0) {
		memcpy(skipped, v, (size_t) n * sizeof *v);
		for (int i = 0; i < n; i++) skipped[i].flags |= F_SKIP | (s->skip ? F_SKIP_ODD : 0);
		v = skipped;
	}
	// The GPU's coordinates are 11 bits, so a span that starts left of -1024 (or a line above it) is drawn
	// 2048 further on, shaded as if it were where it was. A primitive that starts there is moved there
	// whole. The GPU wraps a primitive that crosses -1024 span by span, which isn't done here.
	int32_t const xWrap = bx0 < -1024 ? 2048 : 0, yWrap = by0 < -1024 ? 2048 : 0;
	if (xWrap || yWrap) {
		if (v != skipped) memcpy(skipped, v, (size_t) n * sizeof *v);
		for (int i = 0; i < n; i++) {
			skipped[i].x = (int16_t) (skipped[i].x + xWrap * 16);
			skipped[i].y = (int16_t) (skipped[i].y + yWrap * 16);
			skipped[i].flags |= (xWrap ? F_X11 : 0) | (yWrap ? F_Y11 : 0);
		}
		v = skipped;
		bx0 += xWrap, bx1 += xWrap, by0 += yWrap, by1 += yWrap;
	}
	// A drawing area that ends before it starts has nothing in it
	if (clip[2] <= clip[0] || clip[3] <= clip[1]) return;
	int32_t const top[4] = { clip[0], clip[1], clip[2], clip[3] < 512 ? clip[3] : 512 };
	int32_t const wrapped[4] = { clip[0], clip[1] > 512 ? clip[1] - 512 : 0, clip[2], clip[3] - 512 };
	if (top[1] < top[3] && by0 < 512) emitIn(r, s, v, n, textured, top, 0);
	if (wrapped[1] < wrapped[3] && by1 > 512) emitIn(r, s, v, n, textured, wrapped, F_WRAP);
	if (bx0 < clip[0]) bx0 = clip[0];
	if (by0 < clip[1]) by0 = clip[1];
	if (bx1 > clip[2]) bx1 = clip[2];
	if (by1 > clip[3]) by1 = clip[3];
	markDirty(r, bx0, by0, bx1, by1);
	markDirty(r, bx0, by0 - 512, bx1, by1 - 512);
}

static void setPlanes(struct Vertex* v, const struct GlrPlane planes[5]) {
	for (int i = 0; i < 5; i++) {
		v->plane[i] = planes[i].base;
		v->plane[5 + i] = planes[i].dx;
		v->plane[10 + i] = planes[i].dy;
	}
	v->plane[15] = 0;
}

// ---- GPU time: the timer starts where a frame starts and stops where it ends. Frames the GPU has
// finished are collected in order, without waiting.

static void timesTaken(struct Glr* r) {
	uint64_t ns;
	while (gfxTimerTake(r->device, r->timer, &ns)) {
		r->nanoseconds += ns;
		r->frames++;
	}
	for (int k = 0; k < GLR_TIMES; k++) {
		while (r->parts[k] && gfxTimerTake(r->device, r->parts[k], &ns)) r->partNanoseconds[k] += ns;
	}
}

static void timeFrame(struct Glr* r, bool start) {
	if (start) {
		gfxTimerStart(r->device, r->timer);
		r->timingOpen = true;
		return;
	}
	gfxTimerStop(r->device, r->timer);
	r->timingOpen = false;
	timesTaken(r);
}

#define FRAME_STARTS(r) \
	if ((r)->timing && !(r)->timingOpen) timeFrame(r, true)

bool glrTiming(struct Glr* r, bool on) {
	if (on && !r->timer) r->timer = gfxCreateTimer(r->device);
	if (on && !r->timer) return false;
	for (int k = 0; on && gfxCaps(r->device)->timersOverlap && k < GLR_TIMES; k++) {
		if (!r->parts[k]) r->parts[k] = gfxCreateTimer(r->device);
	}
	if (r->timingOpen) timeFrame(r, false);
	// Anything timed before is thrown away
	if (r->timer) {
		gfxFinish(r->device);
		timesTaken(r);
	}
	r->timing = on;
	r->nanoseconds = r->frames = 0;
	memset(r->partNanoseconds, 0, sizeof r->partNanoseconds);
	return true;
}

void glrGpuTimes(struct Glr* r, uint64_t nanoseconds[GLR_TIMES]) {
	memcpy(nanoseconds, r->partNanoseconds, sizeof r->partNanoseconds);
}

void glrGpuTime(struct Glr* r, bool wait, uint64_t* nanoseconds, uint64_t* frames) {
	if (r->timing) {
		if (wait) gfxFinish(r->device);
		timesTaken(r);
	}
	*nanoseconds = r->nanoseconds;
	*frames = r->frames;
}

// ---- Primitives

// GLR_FAST interpolates colours and texture coordinates across a primitive with F_PRECISE, the same way
// PGXP's are. Its values sit a little past the exact ones, so a value that falls on a whole number (as a
// scaled-up texel's edge does) ends up on the same side as the console's after interpolation.
#define FAST_BIAS (1.0f / 512)

// A plane's value at VRAM pixel x, y, fraction included, for GLR_FAST.
static float planeAt(const struct GlrPlane* plane, int32_t x, int32_t y) {
	return (float) (plane->base + plane->dx * (uint32_t) x + plane->dy * (uint32_t) y) / 16777216.0f + FAST_BIAS;
}

void glrTriangle(struct Glr* r, const struct GlrState* s, const int32_t xy[3][2], const struct GlrPlane planes[5], const int32_t uvRect[4],
                 bool textured, bool raw, bool dither, const struct GlrPrecise* precise) {
	FRAME_STARTS(r);
	if (textured) needTexture(r, s, uvRect[0], uvRect[1], uvRect[2], uvRect[3]);
	struct Vertex v[3];
	uint32_t flags = (uint32_t) ((textured ? F_TEXTURED : 0) | (raw ? F_RAW : 0) | (dither ? F_DITHER : 0) | (s->maskSet ? F_MASK : 0) |
	                             (precise ? F_PRECISE : 0));
	int32_t x0 = xy[0][0], x1 = xy[0][0], y0 = xy[0][1], y1 = xy[0][1];
	float bounds[4] = { (float) uvRect[0], (float) uvRect[1], (float) uvRect[2], (float) uvRect[3] };
	for (int i = 0; i < 3; i++) {
		int32_t px = xy[i][0], py = xy[i][1];
		v[i].x = (int16_t) (px * 16);
		v[i].y = (int16_t) (py * 16);
		v[i].uvw[0] = v[i].uvw[1] = 0;
		v[i].uvw[2] = 1;
		v[i].rgb[0] = v[i].rgb[1] = v[i].rgb[2] = 0;
		if (precise) {
			v[i].x = (int16_t) lroundf(precise->x[i] * 16);
			v[i].y = (int16_t) lroundf(precise->y[i] * 16);
			v[i].uvw[0] = precise->u[i];
			v[i].uvw[1] = precise->v[i];
			v[i].uvw[2] = precise->w[i];
			v[i].flags = flags | (precise->perspective ? F_PERSPECTIVE : 0) | (precise->depth && r->depth ? F_DEPTH : 0);
			memcpy(v[i].rgb, precise->rgb[i], sizeof v[i].rgb);
			px = (int32_t) floorf(precise->x[i]);
			py = (int32_t) floorf(precise->y[i]);
		}
		memcpy(v[i].bounds, bounds, sizeof bounds);
		if (!precise) v[i].flags = flags;
		if (!precise && (r->options & GLR_FAST)) {
			v[i].flags |= F_PRECISE;
			v[i].uvw[0] = planeAt(&planes[0], px, py);
			v[i].uvw[1] = planeAt(&planes[1], px, py);
			for (int k = 0; k < 3; k++) v[i].rgb[k] = planeAt(&planes[2 + k], px, py);
		}
		texInfo(s, &v[i]);
		setPlanes(&v[i], planes);
		if (px < x0) x0 = px;
		if (px > x1) x1 = px;
		if (py < y0) y0 = py;
		if (py > y1) y1 = py;
	}
	emit(r, s, v, 3, textured, x0, y0, x1 + 2, y1 + 2);
}

// A constant's plane.
static struct GlrPlane flat(uint32_t value) {
	return (struct GlrPlane) { value << 24 | 1u << 23, 0, 0 };
}

void glrSprite(struct Glr* r, const struct GlrState* s, int32_t x, int32_t y, int32_t w, int32_t h, uint32_t u, uint32_t v, uint32_t color,
               bool flipX, bool flipY, bool textured, bool raw) {
	FRAME_STARTS(r);
	if (w <= 0 || h <= 0) return;
	// u steps by one a pixel across (down with a flip, from u | 1), v by one a line
	uint32_t u0 = flipX ? (u | 1) : u, du = flipX ? ~0u : 1, dv = flipY ? ~0u : 1;
	struct GlrPlane planes[5] = { { ((u0 - du * (uint32_t) x) << 24) | 1u << 23, du << 24, 0 },
	                              { ((v - dv * (uint32_t) y) << 24) | 1u << 23, 0, dv << 24 },
	                              flat(color & 0xFF), flat(color >> 8 & 0xFF), flat(color >> 16 & 0xFF) };
	struct Vertex q = { 0 };
	q.flags = (uint32_t) ((textured ? F_TEXTURED : 0) | (raw ? F_RAW : 0) | (s->maskSet ? F_MASK : 0) | (textured && !flipX && (u & 1) ? F_ODD_U : 0));
	// (the texels it covers, for filtering)
	uint32_t ue = u0 + du * (uint32_t) (w - 1), ve = v + dv * (uint32_t) (h - 1);
	q.bounds[0] = (float) ((flipX ? ue : u0) & 255);
	q.bounds[1] = (float) ((flipY ? ve : v) & 255);
	q.bounds[2] = (float) ((flipX ? u0 : ue) & 255);
	q.bounds[3] = (float) ((flipY ? v : ve) & 255);
	// (a sprite past its page's edge wraps to its start: all of that side is read)
	if (textured) {
		bool wrapU = q.bounds[2] < q.bounds[0], wrapV = q.bounds[3] < q.bounds[1];
		needTexture(r, s, wrapU ? 0 : (int32_t) q.bounds[0], wrapV ? 0 : (int32_t) q.bounds[1], wrapU ? 255 : (int32_t) q.bounds[2],
		            wrapV ? 255 : (int32_t) q.bounds[3]);
	}
	if (q.bounds[2] < q.bounds[0]) q.bounds[2] = 255;
	if (q.bounds[3] < q.bounds[1]) q.bounds[3] = 255;
	q.uvw[2] = 1;
	texInfo(s, &q);
	setPlanes(&q, planes);
	struct Vertex c[4];
	for (int i = 0; i < 4; i++) {
		c[i] = q;
		c[i].x = (int16_t) ((i & 1 ? x + w : x) * 16);
		c[i].y = (int16_t) ((i & 2 ? y + h : y) * 16);
		if (r->options & GLR_FAST) {
			// (u and v counted with their signs, so that a flipped sprite's coordinates below 0 interpolate)
			c[i].flags |= F_PRECISE;
			c[i].uvw[0] = (float) ((int32_t) u0 + (flipX ? -1 : 1) * (i & 1 ? w : 0)) + 0.5f + FAST_BIAS;
			c[i].uvw[1] = (float) ((int32_t) v + (flipY ? -1 : 1) * (i & 2 ? h : 0)) + 0.5f + FAST_BIAS;
			for (int k = 0; k < 3; k++) c[i].rgb[k] = (float) (color >> 8 * k & 0xFF) + 0.5f + FAST_BIAS;
		}
	}
	struct Vertex t[6] = { c[0], c[1], c[2], c[1], c[3], c[2] };
	emit(r, s, t, 6, textured, x, y, x + w, y + h);
}

void glrLine(struct Glr* r, const struct GlrState* s, const struct GlrVertex in[2], bool dither) {
	FRAME_STARTS(r);
	struct GlrVertex p[2] = { in[0], in[1] };
	int32_t adx = abs(p[1].x - p[0].x), ady = abs(p[1].y - p[0].y), k = adx > ady ? adx : ady;
	if (adx >= 1024 || ady >= 512) return;
	if (p[0].x >= p[1].x && k) {
		struct GlrVertex t = p[0];
		p[0] = p[1];
		p[1] = t;
	}
	// The GPU's color steps (12 fraction bits) along the line, as planes over the major axis
	bool xMajor = adx >= ady && adx;
	int32_t dir = xMajor ? 1 : (p[1].y >= p[0].y ? 1 : -1), origin = xMajor ? p[0].x : p[0].y;
	uint32_t c0[3] = { p[0].r, p[0].g, p[0].b }, c1[3] = { p[1].r, p[1].g, p[1].b };
	struct GlrPlane planes[5] = { flat(0), flat(0) };
	for (int i = 0; i < 3; i++) {
		uint32_t step = k ? (uint32_t) ((int32_t) ((c1[i] - c0[i]) << 12) / k) : 0, start = c0[i] << 12 | 1u << 11;
		uint32_t d = (uint32_t) dir * (step << 12);
		planes[2 + i] = (struct GlrPlane) { (start << 12) - d * (uint32_t) origin, xMajor ? d : 0, xMajor ? 0 : d };
	}
	struct Vertex q = { 0 };
	q.uvw[2] = 1;
	q.flags = (uint32_t) ((dither ? F_DITHER : 0) | (s->maskSet ? F_MASK : 0));
	texInfo(s, &q);
	setPlanes(&q, planes);
	// At 1x, draw exactly the pixels the GPU steps to: k + 1 steps in 32.32 fixed point from p[0], each
	// axis starting half a pixel in (less 1024 where it steps backwards), the major axis moving a pixel a
	// step. The fragment shader works out the minor axis at its pixel's step and keeps the pixel if it's
	// on the line. Planes u and v, which a line doesn't use, give it the start, the step count, the major
	// axis and its direction, and the minor axis's step and start. The quad is a pixel and a half wider on
	// each side and a pixel longer at each end, so it covers all of them. At scales over 1 only the quad is
	// drawn, which gives a line as thin and smooth as the scale allows.
	int32_t dx = p[1].x - p[0].x, dy = p[1].y - p[0].y;
	bool wide = adx >= ady, exact = r->scale == 1 && k;
	if (exact) {
		int64_t sx = (int64_t) ((uint64_t) (int64_t) dx << 32), sy = (int64_t) ((uint64_t) (int64_t) dy << 32);
		sx += sx < 0 ? -(k - 1) : sx > 0 ? k - 1 : 0;
		sy += sy < 0 ? -(k - 1) : sy > 0 ? k - 1 : 0;
		int64_t const dxdk = sx / k, dydk = sy / k, minor = wide ? dydk : dxdk;
		uint32_t const start = wide && dydk >= 0 ? 1u << 31 : (1u << 31) - 1024;
		int32_t const whole = (int32_t) (minor >> 32);  // the step's whole pixels: -1, 0 or 1
		q.flags |= F_LINE;
		q.plane[0] = (uint32_t) (uint16_t) p[0].x | (uint32_t) (uint16_t) p[0].y << 16;
		q.plane[1] = start;
		q.plane[5] = (uint32_t) k | (wide ? 0 : 1u << 11) | (dy < 0 ? 1u << 12 : 0) | (uint32_t) (whole + 1) << 13;
		q.plane[10] = (uint32_t) minor;
	}
	int32_t ex = k ? dx * 8 / k : 8, ey = k ? dy * 8 / k : 0, thick = exact ? 24 : 8;
	if (exact) ex *= 2, ey *= 2;
	struct Vertex c[4];
	for (int i = 0; i < 4; i++) {
		const struct GlrVertex* e = &p[i >> 1];
		int32_t along = i >> 1 ? 1 : -1, side = (i & 1) ? thick : -thick;
		c[i] = q;
		c[i].x = (int16_t) (e->x * 16 + along * ex + (wide ? 0 : side));
		c[i].y = (int16_t) (e->y * 16 + along * ey + (wide ? side : 0));
		// An exact line at 1x keeps its steps, and only its colours are interpolated
		if (r->options & GLR_FAST) {
			c[i].flags |= F_PRECISE;
			c[i].rgb[0] = (float) e->r + 0.5f + FAST_BIAS;
			c[i].rgb[1] = (float) e->g + 0.5f + FAST_BIAS;
			c[i].rgb[2] = (float) e->b + 0.5f + FAST_BIAS;
		}
	}
	struct Vertex t[6] = { c[0], c[1], c[2], c[1], c[3], c[2] };
	int32_t x0 = p[0].x < p[1].x ? p[0].x : p[1].x, y0 = p[0].y < p[1].y ? p[0].y : p[1].y;
	emit(r, s, t, 6, false, x0 - 1, y0 - 1, x0 + adx + 2, y0 + ady + 2);
}

// A rectangle split where it wraps around VRAM's edges: up to 4 pieces (x, y, w, h).
static int pieces(int32_t x, int32_t y, int32_t w, int32_t h, int32_t out[4][4]) {
	int n = 0;
	x &= 1023;
	y &= 511;
	for (int py = 0; py < 2; py++) {
		int32_t ys = py ? 0 : y, hs = py ? y + h - 512 : (y + h > 512 ? 512 - y : h);
		if (hs <= 0) continue;
		for (int px = 0; px < 2; px++) {
			int32_t xs = px ? 0 : x, ws = px ? x + w - 1024 : (x + w > 1024 ? 1024 - x : w);
			if (ws <= 0) continue;
			out[n][0] = xs;
			out[n][1] = ys;
			out[n][2] = ws;
			out[n][3] = hs;
			n++;
		}
	}
	return n;
}

// For VRAM written other than by drawing, resets the depth to the farthest.
static void depthCleared(struct Glr* r, int32_t x, int32_t y, int32_t w, int32_t h) {
	if (!r->depth) return;
	int s = r->scale;
	int32_t p[4][4];
	int const n = pieces(x, y, w, h, p);
	vramPassOverPieces(r, p, n);
	for (int i = n; i-- > 0;) gfxClearRect(r->device, -1, p[i][0] * s, p[i][1] * s, p[i][2] * s, p[i][3] * s, (const float[4]) { 1, 0, 0, 0 });
}

void glrFill(struct Glr* r, int32_t x, int32_t y, int32_t w, int32_t h, uint32_t color, int skip) {
	FRAME_STARTS(r);
	if (glrLogFile) fprintf(glrLogFile, "fill %d,%d %dx%d %06x skip %d\n", x, y, w, h, color, skip);
	r->stats[GLR_FILLS]++;
	if (skip >= 0) {
		// Every other line: drawn as rectangles, without the clip area or the mask
		struct GlrState s = { 0, 0, 1023, 511, 0, 0, 0, 0, 0, 0, 0, false, false, false, -1, 0, skip };
		int32_t p[4][4];
		for (int i = pieces(x, y, w, h, p); i-- > 0;) glrSprite(r, &s, p[i][0], p[i][1], p[i][2], p[i][3], 0, 0, color & 0xF8F8F8, false, false, false, true);
		return;
	}
	flush(r);
	int s = r->scale;
	int32_t p[4][4];
	int const n = pieces(x, y, w, h, p);
	vramPassOverPieces(r, p, n);
	float const value[4] = { ((float) (color & 0xF8) + 0.25f) / 255.0f, ((float) (color >> 8 & 0xF8) + 0.25f) / 255.0f,
		                     ((float) (color >> 16 & 0xF8) + 0.25f) / 255.0f, 0 };
	timed(r, GLR_TIME_WRITES, true);
	for (int i = n; i-- > 0;) {
		gfxClearRect(r->device, 0, p[i][0] * s, p[i][1] * s, p[i][2] * s, p[i][3] * s, value);
		markDirty(r, p[i][0], p[i][1], p[i][0] + p[i][2], p[i][1] + p[i][3]);
	}
	timed(r, GLR_TIME_WRITES, false);
	depthCleared(r, x, y, w, h);
}

// Copies a rectangle from the sample copy as it is, after bringing what it reads up to date.
static void copyPart(struct Glr* r, int32_t sx, int32_t sy, int32_t dx, int32_t dy, int32_t w, int32_t h, bool maskSet, bool maskEval) {
	needSample(r, sx, sy, w, h);
	flush(r);
	int32_t p[4][4];
	int const n = pieces(dx, dy, w, h, p);
	vramPassOverPieces(r, p, n);
	useBlit(r, BLIT_COPY, maskEval ? BLEND_KEEP_MASKED : BLEND_NONE, r->sample, GFX_NEAREST);
	timed(r, GLR_TIME_WRITES, true);
	for (int i = n; i-- > 0;) {
		blitRect(r, p[i][0], p[i][1], p[i][2], p[i][3], (sx + p[i][0] - (dx & 1023)) & 1023, (sy + p[i][1] - (dy & 511)) & 511, maskSet);
		markDirty(r, p[i][0], p[i][1], p[i][0] + p[i][2], p[i][1] + p[i][3]);
	}
	timed(r, GLR_TIME_WRITES, false);
}

void glrCopy(struct Glr* r, int32_t sx, int32_t sy, int32_t dx, int32_t dy, int32_t w, int32_t h, bool maskSet, bool maskEval) {
	FRAME_STARTS(r);
	if (glrLogFile) fprintf(glrLogFile, "copy %d,%d -> %d,%d %dx%d\n", sx, sy, dx, dy, w, h);
	r->stats[GLR_COPIES]++;
	// The GPU copies a line at a time from the top, 128 pixels at a time, reading each 128 before writing
	// them. Where the rectangles overlap, a line reads what earlier lines wrote, or, on the same lines,
	// what the previous 128 pixels wrote. So the copy is done in parts in that order, each reading the
	// sample copy as the earlier parts left it. Copying down, the parts are bands as tall as the distance
	// from a source line to where it goes. Copying right along the same lines, they're 128 columns wide.
	// Copying up or left, a line never reads anything the copy has written yet, so it's one part.
	int32_t lag = (dy - sy) & 511, shift = (dx - sx) & 1023;
	bool columns = w >= 1024 || shift < w || shift > 1024 - w;
	int32_t band = h, step = w;
	if (columns && lag > 0 && lag < h) {
		band = lag;
	} else if (lag == 0 && shift > 0 && shift < w) {
		step = 128;
	}
	for (int32_t y = 0; y < h; y += band) {
		for (int32_t x = 0; x < w; x += step) {
			copyPart(r, sx + x, sy + y, dx + x, dy + y, step < w - x ? step : w - x, band < h - y ? band : h - y, maskSet, maskEval);
		}
	}
	depthCleared(r, dx, dy, w, h);
}

// Puts a rectangle of the CPU's words into the staging rows, in VRAM's colors.
static void stage(struct Glr* r, const uint16_t* vram, int32_t x, int32_t y, int32_t w, int32_t h) {
	uint32_t* row = r->staging;
	for (int32_t j = 0; j < h; j++) {
		const uint16_t* src = &vram[(y + j) * 1024 + x];
		for (int32_t i = 0; i < w; i++) {
			uint32_t v = src[i];
			row[j * w + i] = (v & 31) << 3 | ((v >> 5) & 31) << 11 | ((v >> 10) & 31) << 19 | (v >> 15) * 0xFF000000u;
		}
	}
}

void glrUpload(struct Glr* r, const uint16_t* vram, int32_t x, int32_t y, int32_t w, int32_t h, bool maskEval) {
	FRAME_STARTS(r);
	if (glrLogFile) fprintf(glrLogFile, "upload %d,%d %dx%d%s\n", x, y, w, h, maskEval ? " masked" : "");
	r->stats[GLR_UPLOADS]++;
	flush(r);
	// gfx can't end a transient pass for a moment, because its samples would be lost, so end it here
	if (r->transient) endPass(r);
	int32_t p[4][4];
	int n = pieces(x, y, w, h, p);
	// At 1x the words go straight into VRAM's image. Otherwise they go through a pass, which scales them
	// up, keeps masked pixels (with the mask test) and draws into MSAA's VRAM.
	bool direct = r->scale == 1 && !maskEval && !r->msaa;
	timed(r, GLR_TIME_WRITES, true);
	for (int i = 0; i < n; i++) {
		stage(r, vram, p[i][0], p[i][1], p[i][2], p[i][3]);
		gfxUploadTexture(r->device, direct ? r->target : r->words, p[i][0], p[i][1], p[i][2], p[i][3], r->staging, 0);
	}
	depthCleared(r, x, y, w, h);
	if (!direct) {
		vramPassOverPieces(r, p, n);
		useBlit(r, BLIT_WORDS, maskEval ? BLEND_KEEP_MASKED : BLEND_NONE, r->sample, GFX_NEAREST);
		for (int i = 0; i < n; i++) blitRect(r, p[i][0], p[i][1], p[i][2], p[i][3], 0, 0, false);
	}
	timed(r, GLR_TIME_WRITES, false);
	for (int i = 0; i < n; i++) markDirty(r, p[i][0], p[i][1], p[i][0] + p[i][2], p[i][1] + p[i][3]);
}

// Sets up what's drawn into as the options ask: with MSAA, a multisampled VRAM that starts as a copy of
// VRAM's image, and next to it the PGXP depth buffer with the same sample count.
static void surfaces(struct Glr* r) {
	resolve(r);
	endPass(r);
	int samples = r->options & GLR_MSAA_MASK ? 1 << ((r->options & GLR_MSAA_MASK) >> GLR_MSAA_SHIFT) : 1;
	while (samples > 1 && samples > gfxCaps(r->device)->maxSamples) samples >>= 1;
	bool const tiler = r->mali && !(r->options & GLR_WHOLE_PASSES);
	bool const transient = samples > 1 && ((r->options & GLR_MSAA_TRANSIENT) || tiler);
	bool const depth = r->options & GLR_DEPTH, again = samples != (r->samples ? r->samples : 1) || transient != r->transient;
	int32_t const w = 1024 * r->scale, h = 512 * r->scale;
	if (again && r->msaa) {
		gfxDestroyTexture(r->device, r->msaa);
		r->msaa = NULL;
	}
	if (r->depth && (again || !depth)) {
		gfxDestroyTexture(r->device, r->depth);
		r->depth = NULL;
	}
	if (again && samples > 1) {
		unsigned const usage = GFX_TEXTURE_TARGET | (transient ? GFX_TEXTURE_TRANSIENT : 0);
		r->msaa = gfxCreateTexture(r->device, &(struct GfxTextureInfo) { w, h, GFX_FORMAT_RGBA8, usage, samples });
		if (!r->msaa) samples = 1;
	}
	r->samples = samples;
	r->transient = transient && r->msaa;
	r->tight = r->transient || (r->options & GLR_TIGHT_PASSES) || tiler;
	if (depth && !r->depth) {
		r->depth = gfxCreateTexture(r->device, &(struct GfxTextureInfo) { w, h, GFX_FORMAT_DEPTH_STENCIL, GFX_TEXTURE_TARGET, samples });
		memset(r->depthClip, 0, sizeof r->depthClip);
	}
	if (again && r->msaa && !r->transient) {
		memset(r->unresolved, 0, sizeof r->unresolved);
		vramPassOver(r, 0, 0, 1024, 512);
		useBlit(r, BLIT_COPY, BLEND_NONE, r->target, GFX_NEAREST);
		blitRect(r, 0, 0, 1024, 512, 0, 0, false);
	}
}

void glrTexrep(struct Glr* r, struct Texrep* t) {
	for (int i = 0; i < r->replacedCount; i++) gfxDestroyTexture(r->device, r->replaced[i].texture);
	r->replacedCount = 0;
	texrepDestroy(r->texrep);
	r->texrep = t;
}

// Finds a replacement's texture, making it from its PNG the first time. Textures are kept with the most
// recently used first, and the one found moves to the front. Returns false if there's none.
static bool replacement(struct Glr* r, int32_t w, int32_t h, uint64_t hash) {
	int n = r->replacedCount, i = 0;
	while (i < n && !(r->replaced[i].hash == hash && r->replaced[i].w == w && r->replaced[i].h == h)) i++;
	if (i == n) {
		int pw, ph;
		uint8_t* pixels = texrepLoad(r->texrep, w, h, hash, &pw, &ph);
		if (!pixels) return false;
		GfxTexture* t = makeTexture(r, pw, ph, GFX_FORMAT_RGBA8, GFX_TEXTURE_SAMPLED);
		if (t) gfxUploadTexture(r->device, t, 0, 0, pw, ph, pixels, 0);
		free(pixels);
		if (!t) return false;
		if (n == (int) (sizeof r->replaced / sizeof *r->replaced)) gfxDestroyTexture(r->device, r->replaced[--n].texture);
		else r->replacedCount++;
		i = n;
		r->replaced[i].hash = hash;
		r->replaced[i].w = w;
		r->replaced[i].h = h;
		r->replaced[i].texture = t;
		// Filtered when it has more detail than the words it replaces
		r->replaced[i].filtered = pw > w || ph > h;
	}
	// (to the front)
	__typeof__(r->replaced[0]) e = r->replaced[i];
	memmove(&r->replaced[1], &r->replaced[0], (size_t) i * sizeof e);
	r->replaced[0] = e;
	return true;
}

void glrUploaded(struct Glr* r, const uint16_t* vram, int32_t x, int32_t y, int32_t w, int32_t h, bool maskEval) {
	FRAME_STARTS(r);
	glrUpload(r, vram, x, y, w, h, maskEval);
	if (!r->texrep || w < 8 || h < 8 || w > 1024 || h > 512) return;
	uint64_t hash = texrepHash(vram, x, y, w, h);
	// (dumped from 16x16 up: smaller ones are mostly palettes and bits of text)
	if (w >= 16 && h >= 16) texrepDump(r->texrep, vram, x, y, w, h, hash);
	if (!texrepHas(r->texrep, w, h, hash) || x + w > 1024 || y + h > 512) return;
	if (!replacement(r, w, h, hash)) return;
	// The words' semi-transparency bits come from the words texture: at 1x it's not been filled
	if (r->scale == 1) {
		if (r->transient) endPass(r);
		stage(r, vram, x, y, w, h);
		gfxUploadTexture(r->device, r->words, x, y, w, h, r->staging, 0);
	}
	vramPassOver(r, x, y, x + w, y + h);
	useBlit(r, BLIT_REPLACEMENT, BLEND_NONE, r->replaced[0].texture, r->replaced[0].filtered ? GFX_LINEAR : GFX_NEAREST);
	blitRect(r, x, y, w, h, w * r->scale, h * r->scale, false);
	markDirty(r, x, y, x + w, y + h);
}

void glrOptions(struct Glr* r, int options) {
	if (options == r->options) return;
	flush(r);
	int was = r->options;
	r->options = options;
	if ((was ^ options) & (GLR_DEPTH | GLR_MSAA_MASK | GLR_MSAA_TRANSIENT | GLR_TIGHT_PASSES | GLR_WHOLE_PASSES)) surfaces(r);
	prepareDraws(r);
}

void glrStats(struct Glr* r, uint64_t stats[GLR_STATS]) {
	memcpy(stats, r->stats, sizeof r->stats);
}

// ---- The picture

// Draws the picture into a target of the picture's size. With downsampling, that's the picture at scale
// before it's averaged down.
static void picturePass(struct Glr* r, GfxTexture* into) {
	GfxDevice* d = r->device;
	resolve(r);
	endPass(r);
	timed(r, GLR_TIME_PICTURE, true);
	gfxBeginPass(d, &(struct GfxPass) { .colors = { { into, r->pictureOff ? GFX_CLEAR : GFX_DISCARD, false, { 0, 0, 0, 1 } } } });
	if (!r->pictureOff) {
		// The picture reads VRAM's image itself
		useBlit(r, r->picture24 ? (r->options & GLR_CHROMA ? BLIT_CHROMA : BLIT_PICTURE24) : BLIT_PICTURE15, BLEND_NONE, r->target, GFX_NEAREST);
		struct BlitConstants k = { { 0, 0, r->pictureX & 1023, r->pictureY & 511 }, 0 };
		gfxConstants(d, &k, sizeof k);
		gfxDraw(d, 3, 0);
	}
	gfxEndPass(d);
	timed(r, GLR_TIME_PICTURE, false);
}

// The picture made now if it was left for later.
static void pictureMade(struct Glr* r) {
	if (!r->pending) return;
	picturePass(r, r->picture);
	r->pending = false;
}

// Returns a picture-sized texture, making it again when the size changes.
static GfxTexture* sized(struct Glr* r, GfxTexture* t, int* tw, int* th, int w, int h) {
	if (t && *tw == w && *th == h) return t;
	if (t) gfxDestroyTexture(r->device, t);
	*tw = w, *th = h;
	return makeTexture(r, w, h, GFX_FORMAT_RGBA8, GFX_TEXTURE_TARGET | GFX_TEXTURE_SAMPLED);
}

void glrPicture(struct Glr* r, int32_t x, int32_t y, int32_t width, int32_t height, bool mode24, bool off) {
	FRAME_STARTS(r);
	r->stats[GLR_FRAMES]++;
#ifdef ARQPSX_DIAGNOSTICS
	if (glrLogFile) {
		fprintf(glrLogFile, "display frame=%llu x=%d y=%d width=%d height=%d mode24=%d off=%d scale=%d\n", (unsigned long long) (r->stats[GLR_FRAMES] - 1), x, y, width, height, mode24, off, r->scale);
		fflush(glrLogFile);
		if (r->stats[GLR_FRAMES] >= 8) { fclose(glrLogFile); glrLogFile = NULL; }
	}
#endif
	flush(r);
	endPass(r);
	int s = r->scale;
	if (width < 1) width = 1;
	if (height < 1) height = 1;
	// Downsampled, the picture is made at scale and averaged down to the GPU's own size
	bool down = (r->options & GLR_DOWNSAMPLE) && s > 1;
	int ps = down ? 1 : s;
	r->picture = sized(r, r->picture, &r->pictureW, &r->pictureH, width * ps, height * ps);
	if (down) r->full = sized(r, r->full, &r->fullW, &r->fullH, width * s, height * s);
	r->pictureX = x, r->pictureY = y, r->picture24 = mode24, r->pictureOff = off;
	// (made where the frontend asks for it)
	r->pending = r->later && !down;
	if (r->picture && !r->pending && (!down || r->full)) {
		picturePass(r, down ? r->full : r->picture);
		if (down) {
			gfxBeginPass(r->device, &(struct GfxPass) { .colors = { { r->picture, GFX_DISCARD, false, { 0 } } } });
			useBlit(r, BLIT_DOWNSAMPLE, BLEND_NONE, r->full, GFX_NEAREST);
			struct BlitConstants k = { { 0 }, 0 };
			gfxConstants(r->device, &k, sizeof k);
			gfxDraw(r->device, 3, 0);
			gfxEndPass(r->device);
		}
	}
	if (r->timingOpen) timeFrame(r, false);
}

void glrCrosshair(struct Glr* r, float x, float y, uint32_t color) {
	if (!r->picture) return;
	pictureMade(r);
	int cx = (int) (x * (float) r->pictureW), cy = (int) (y * (float) r->pictureH);
	int arm = r->pictureH / 40 + 2, thick = r->scale > 1 ? r->scale : 1;
	float const value[4] = { (float) (color >> 16 & 255) / 255.0f, (float) (color >> 8 & 255) / 255.0f, (float) (color & 255) / 255.0f, 1 };
	int rects[2][4] = { { cx - arm, cy - thick / 2, arm * 2 + 1, thick }, { cx - thick / 2, cy - arm, thick, arm * 2 + 1 } };
	gfxBeginPass(r->device, &(struct GfxPass) { .colors = { { r->picture, GFX_LOAD, false, { 0 } } } });
	for (int i = 0; i < 2; i++) {
		// Clip to the picture
		int x0 = rects[i][0] < 0 ? 0 : rects[i][0], y0 = rects[i][1] < 0 ? 0 : rects[i][1];
		int x1 = rects[i][0] + rects[i][2], y1 = rects[i][1] + rects[i][3];
		x1 = x1 > r->pictureW ? r->pictureW : x1;
		y1 = y1 > r->pictureH ? r->pictureH : y1;
		if (x1 > x0 && y1 > y0) gfxClearRect(r->device, 0, x0, y0, x1 - x0, y1 - y0, value);
	}
	gfxEndPass(r->device);
}

void glrPictureSize(struct Glr* r, int* width, int* height) {
	*width = r->pictureW;
	*height = r->pictureH;
}

GfxTexture* glrPictureTexture(struct Glr* r) {
	pictureMade(r);
	return r->picture;
}

void glrPictureLater(struct Glr* r, bool later) {
	r->later = later;
}

void glrPictureInto(struct Glr* r, GfxTexture* target) {
	if (!r->picture) return;
	if (r->pending) {
		picturePass(r, target);
		r->pending = false;
		return;
	}
	gfxCopyTexture(r->device, target, 0, 0, r->picture, 0, 0, r->pictureW, r->pictureH);
}

#ifdef ARQPSX_DIAGNOSTICS
// Diagnostic capture. Called on the renderer thread after the frontend copy is queued.
static void diagnosticDump(struct Glr* r, GfxTexture* texture, int x, int y, int width, int height, const char* path) {
	GfxReadback* rb = gfxCreateReadback(r->device, (size_t) width * height * 4);
	if (!rb) return;
	gfxReadTexture(r->device, rb, texture, x, y, width, height);
	const uint8_t* pixels = gfxReadbackWait(r->device, rb);
	if (pixels) {
		FILE* file = fopen(path, "wb");
		if (file) {
			fprintf(file, "P6\n%d %d\n255\n", width, height);
			for (int i = 0; i < width * height; i++) fwrite(pixels + i * 4, 1, 3, file);
			fclose(file);
		}
	}
	gfxDestroyReadback(r->device, rb);
}

void glrDiagnosticCapture(struct Glr* r, GfxTexture* picture, GfxTexture* output, const uint16_t* cpuVram, unsigned frame) {
	char path[128];
	snprintf(path, sizeof path, "/tmp/arqpsx-stage-%02u-meta.txt", frame);
	FILE* meta = fopen(path, "w");
	if (meta) { fprintf(meta, "x=%d y=%d width=%d height=%d mode24=%d off=%d scale=%d\n", r->pictureX, r->pictureY, r->pictureW, r->pictureH, r->picture24, r->pictureOff, r->scale); fclose(meta); }
	snprintf(path, sizeof path, "/tmp/arqpsx-stage-%02u-vram.ppm", frame);
	diagnosticDump(r, r->target, 0, 0, 1024 * r->scale, 512 * r->scale, path);
	int x = (r->pictureX & 1023) * r->scale, y = (r->pictureY & 511) * r->scale;
	if (x + r->pictureW * r->scale <= 1024 * r->scale && y + r->pictureH * r->scale <= 512 * r->scale) {
		snprintf(path, sizeof path, "/tmp/arqpsx-stage-%02u-vram-display.ppm", frame);
		diagnosticDump(r, r->target, x, y, r->pictureW * r->scale, r->pictureH * r->scale, path);
	}
	if (cpuVram && !r->picture24) {
		snprintf(path, sizeof path, "/tmp/arqpsx-stage-%02u-cpu-vram.ppm", frame);
		FILE* file = fopen(path, "wb");
		if (file) {
			fprintf(file, "P6\n%d %d\n255\n", r->pictureW, r->pictureH);
			for (int row = 0; row < r->pictureH; row++) {
				for (int col = 0; col < r->pictureW; col++) {
					uint16_t pixel = cpuVram[((r->pictureY + row) & 511) * 1024 + ((r->pictureX + col) & 1023)];
					fputc((pixel & 31) << 3, file);
					fputc(((pixel >> 5) & 31) << 3, file);
					fputc(((pixel >> 10) & 31) << 3, file);
				}
			}
			fclose(file);
		}
	}
	snprintf(path, sizeof path, "/tmp/arqpsx-stage-%02u-picture.ppm", frame);
	diagnosticDump(r, picture, 0, 0, r->pictureW, r->pictureH, path);
	snprintf(path, sizeof path, "/tmp/arqpsx-stage-%02u-copy.ppm", frame);
	diagnosticDump(r, output, 0, 0, r->pictureW, r->pictureH, path);
}
#endif

// Returns a readback of at least size bytes.
static GfxReadback* readback(struct Glr* r, size_t size) {
	if (r->readback && r->readbackSize >= size) return r->readback;
	if (r->readback) gfxDestroyReadback(r->device, r->readback);
	r->readback = gfxCreateReadback(r->device, size);
	r->readbackSize = r->readback ? size : 0;
	return r->readback;
}

void glrReadPicture(struct Glr* r, uint32_t* pixels) {
	pictureMade(r);
	GfxReadback* rb = r->picture ? readback(r, (size_t) r->pictureW * r->pictureH * 4) : NULL;
	if (!rb) return;
	gfxReadTexture(r->device, rb, r->picture, 0, 0, r->pictureW, r->pictureH);
	const uint8_t* c = gfxReadbackWait(r->device, rb);
	if (!c) return;
	for (int i = 0; i < r->pictureW * r->pictureH; i++, c += 4) pixels[i] = (uint32_t) c[0] << 16 | (uint32_t) c[1] << 8 | c[2];
}

// Reads VRAM's rectangles back at 1x into the same places in vram. Each pixel comes from the middle of
// its scaled-up pixel (which is what the GPU's words read), along with its mask bit.
static void readVram1x(struct Glr* r, uint16_t* vram, const int rects[][4], int count) {
	flush(r);
	resolve(r);
	endPass(r);
	if (!r->vram1x) r->vram1x = makeTexture(r, 1024, 512, GFX_FORMAT_RGBA8, GFX_TEXTURE_TARGET);
	if (!r->vram1x) return;
	gfxBeginPass(r->device, &(struct GfxPass) { .colors = { { r->vram1x, GFX_DISCARD, false, { 0 } } } });
	useBlit(r, BLIT_VRAM1X, BLEND_NONE, r->target, GFX_NEAREST);
	struct BlitConstants k = { { 0 }, 0 };
	gfxConstants(r->device, &k, sizeof k);
	for (int i = 0; i < count; i++) {
		gfxScissor(r->device, rects[i][0], rects[i][1], rects[i][2], rects[i][3]);
		gfxDraw(r->device, 3, 0);
	}
	gfxEndPass(r->device);
	for (int i = 0; i < count; i++) {
		int const x = rects[i][0], y = rects[i][1], w = rects[i][2], h = rects[i][3];
		GfxReadback* rb = readback(r, (size_t) w * (size_t) h * 4);
		if (!rb) return;
		gfxReadTexture(r->device, rb, r->vram1x, x, y, w, h);
		const uint8_t* c = gfxReadbackWait(r->device, rb);
		if (!c) return;
		for (int row = 0; row < h; row++) {
			uint16_t* out = vram + (y + row) * 1024 + x;
			for (int column = 0; column < w; column++, c += 4) out[column] = (uint16_t) (c[0] >> 3 | (c[1] >> 3) << 5 | (c[2] >> 3) << 10 | (c[3] >> 7) << 15);
		}
	}
}

void glrReadVram(struct Glr* r, uint16_t* vram) {
	static const int all[1][4] = { { 0, 0, 1024, 512 } };
	readVram1x(r, vram, all, 1);
}

void glrReadVramRect(struct Glr* r, uint16_t* vram, int x, int y, int width, int height) {
	// Past VRAM's right or bottom edge the rectangle wraps round, as the GPU reads it, so it can be up to
	// four pieces
	int rects[4][4], count = 0;
	for (int dy = 0; dy < height;) {
		int const y0 = (y + dy) & 511, rows = height - dy < 512 - y0 ? height - dy : 512 - y0;
		for (int dx = 0; dx < width && count < 4;) {
			int const x0 = (x + dx) & 1023, columns = width - dx < 1024 - x0 ? width - dx : 1024 - x0;
			rects[count][0] = x0, rects[count][1] = y0, rects[count][2] = columns, rects[count][3] = rows;
			count++;
			dx += columns;
		}
		dy += rows;
	}
	readVram1x(r, vram, rects, count);
}
