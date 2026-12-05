/* Copyright (c) 2026 Magnominus
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include "libretro.h"
#include "options.h"
#include "psx.h"
#include "stick.h"
#include "disc.h"
#include "gfx-egl.h"
#include "gfx-gl.h"
#include "gfx-vulkan.h"
#include "gles.h"
#include "glr.h"
#include "texrep.h"
#include "archive.h"

static retro_environment_t environ_cb;
static retro_video_refresh_t video_cb;
static retro_audio_sample_batch_t audio_batch_cb;
static retro_input_poll_t input_poll_cb;
static retro_input_state_t input_state_cb;
static retro_log_printf_t log_cb;

static struct Psx* psx;
static char gamePath[4096];
static int discs, discIndex;
static bool trayOpen;
static int16_t audio[4096 * 2];
// The GPU renderer runs on the frontend's context or device. With GL that's the frontend's context or one
// that shares its objects. These hold what the renderer makes its device with.
static struct retro_hw_render_callback hw;
// Set when the renderer has its own context sharing objects with the frontend's (EGL). It then runs on a
// thread of its own and the picture is copied into the frontend's framebuffer here. Otherwise it runs
// here, in the frontend's context.
static bool shared;
// Whether auto GPU only giving up for this game has been logged, so it's logged only once.
static bool gpuOnlyToldOff;
// The renderer's own context sharing the frontend's, for when it runs on a thread of its own (gfx-egl.h).
// NULL when it uses the frontend's context on this thread.
static struct GfxEgl* egl;
static struct GfxHost host;
static int glScale = 1;
static int lastW, lastH;
static float lastAspect;
// The frontend's default pad is a DualShock; the original digital pad remains selectable.
#define PAD_DEFAULT RETRO_DEVICE_JOYPAD
#define PAD_DIGITAL RETRO_DEVICE_SUBCLASS(RETRO_DEVICE_JOYPAD, 4)
#define PAD_DUALSHOCK RETRO_DEVICE_SUBCLASS(RETRO_DEVICE_JOYPAD, 0)
#define PAD_MOUSE RETRO_DEVICE_MOUSE
#define PAD_NEGCON RETRO_DEVICE_SUBCLASS(RETRO_DEVICE_ANALOG, 0)
#define PAD_GUNCON RETRO_DEVICE_SUBCLASS(RETRO_DEVICE_LIGHTGUN, 0)
#define PAD_JUSTIFIER RETRO_DEVICE_SUBCLASS(RETRO_DEVICE_LIGHTGUN, 1)
#define PAD_POPN RETRO_DEVICE_SUBCLASS(RETRO_DEVICE_JOYPAD, 1)
#define PAD_TRAIN RETRO_DEVICE_SUBCLASS(RETRO_DEVICE_JOYPAD, 2)
#define PAD_JOGCON RETRO_DEVICE_SUBCLASS(RETRO_DEVICE_ANALOG, 1)
#define PAD_DUALANALOG RETRO_DEVICE_SUBCLASS(RETRO_DEVICE_JOYPAD, 3)
static unsigned padKind[8] = { PAD_DEFAULT, PAD_DEFAULT, PAD_DEFAULT, PAD_DEFAULT, PAD_DEFAULT, PAD_DEFAULT, PAD_DEFAULT, PAD_DEFAULT };
static unsigned analogHeld[8];
static bool analogSeen[8], analogWas[8];
static struct retro_rumble_interface rumble;
// Each Densha de Go! controller's handles: power N, P1-P5 (0-5); brake released, B1-B8, emergency (0-9)
static int powerNotch[8], brakeNotch[8];
static uint16_t trainWas[8];
// The memory cards kept in files of their own (an empty path: the frontend's save RAM, or none)
static char cardPath[2][4096];
static int cardWait[2];
// The requested BIOS for this loaded game, copied from the frontend's option.
static char activeBios[64];

static void logf_(enum retro_log_level level, const char* fmt, ...) {
}

unsigned retro_api_version(void) {
	return RETRO_API_VERSION;
}

void retro_get_system_info(struct retro_system_info* info) {
	memset(info, 0, sizeof *info);
	info->library_version = "1.1";
	info->need_fullpath = true;
#ifdef ARQ_PSX_ARCHIVES
	// The archives build takes .zip and .7z unopened, so a zipped .cue keeps its .bin (RetroArch
	// would unpack the .cue alone); achievements can't identify a disc in one
	info->library_name = "arqPSX Archives";
	info->valid_extensions = "zip|7z|cue|chd|ccd|iso|pbp|ecm|mds|m3u|exe";
	info->block_extract = true;
#else
	// RetroArch unpacks archives itself, so achievements identify the disc inside (one file: a .chd
	// or .pbp)
	info->library_name = "arqPSX";
	info->valid_extensions = "cue|chd|ccd|iso|pbp|ecm|mds|m3u|exe";
	info->block_extract = false;
#endif
}

static int scaleOption(void);

// The GPU renderer's internal resolution the frontend's framebuffer was last sized for.
static int sizedScale;

void retro_get_system_av_info(struct retro_system_av_info* info) {
	bool pal = psx && psx->pal;
	info->geometry.base_width = 320;
	info->geometry.base_height = pal ? 288 : 240;
	int scale = psx && psx->softScale > 1 ? psx->softScale : 1;
	// (a GPU renderer's at its internal resolution: the frontend makes its framebuffer this large, and
	// many GPUs can't make one at 16x)
	if (hw.context_type) {
		scale = scaleOption();
		scale = scale < 1 ? 1 : scale > 16 ? 16 : scale;
		sizedScale = scale;
	}
	info->geometry.max_width = 768 * scale;
	info->geometry.max_height = 576 * scale;
	info->geometry.aspect_ratio = 4.0f / 3.0f;
	// Mednafen's rates: 53693182 / (3412.5 * 262.5) NTSC, 53203425 / (3405 * 312.5) PAL
	info->timing.fps = pal ? 53203425.0 / (3405.0 * 312.5) : 53693182.0 / (3412.5 * 262.5);
	info->timing.sample_rate = 44100;
}

// The disc image in memory when that's asked for.
static bool hasExtension(const char* path, const char* ext);

// A disc in a .zip or .7z: read in place or unpacked when it's loaded (Arqulators' archive.h), as the
// Archives option says, and closed (its unpacked files removed) after
static struct Archive* archive;

static void showMessage(const char* text, unsigned frames) {
	struct retro_message message = { text, frames };
	environ_cb(RETRO_ENVIRONMENT_SET_MESSAGE, &message);
	log_cb(RETRO_LOG_INFO, "arqPSX: %s\n", text);
}

static bool openArchive(const char* path) {
	const char* where = optionValue(environ_cb, "arq_psx_archives");
	enum ArchiveMode mode = !where ? ARCHIVE_RAM : !strcmp(where, "In Place") ? ARCHIVE_IN_PLACE :
	                        !strcmp(where, "RAM, compressed") ? ARCHIVE_RAM_COMPRESSED : !strcmp(where, "Storage") ? ARCHIVE_STORAGE : ARCHIVE_RAM;
	const char* folder = NULL;
	if (mode == ARCHIVE_STORAGE && (!environ_cb(RETRO_ENVIRONMENT_GET_SAVE_DIRECTORY, &folder) || !folder)) folder = NULL;
	char error[512];
	archive = archiveOpen(path, mode, folder, error, sizeof error);
	if (!archive) {
		showMessage(error, 600);
		return false;
	}
	snprintf(gamePath, sizeof gamePath, "%s", archiveImage(archive));
	char text[512];
	archiveDescribe(archive, text, sizeof text);
	strncat(text, " Achievements can't identify a disc in an archive; as a CHD it would start at once and be identified (chdman createcd)",
	        sizeof text - strlen(text) - 1);
	showMessage(text, 600);
	return true;
}

static void preload(void) {
	const char* value = optionValue(environ_cb, "arq_psx_cd_preload");
	// (a disc unpacked into RAM is there already)
	if (archive && (archiveMode(archive) == ARCHIVE_RAM || archiveMode(archive) == ARCHIVE_RAM_COMPRESSED)) return;
	if (psx->disc && value && !strcmp(value, "On") && !discPreload(psx->disc)) {
		log_cb(RETRO_LOG_WARN, "arqPSX: not enough memory to preload the disc; it's read as it goes\n");
	}
}

// Disc control: the discs of an .m3u, swapped with the tray open.
static bool setEject(bool eject) {
	trayOpen = eject;
	if (!psx) return true;
	if (eject) {
		cdromSetDisc(psx, NULL, true);
	} else {
		discClose(psx->disc);
		psx->disc = discOpenIndex(gamePath, discIndex);
		preload();
		cdromSetDisc(psx, psx->disc, false);
	}
	return true;
}

static bool getEject(void) {
	return trayOpen;
}

static unsigned getImageIndex(void) {
	return discIndex;
}

static bool setImageIndex(unsigned index) {
	if (!trayOpen || (int) index >= discs) return false;
	discIndex = index;
	return true;
}

static unsigned getNumImages(void) {
	return discs;
}

static bool replaceImage(unsigned index, const struct retro_game_info* info) {
	return false;
}

static bool addImage(void) {
	return false;
}

#define OFF_ON { { "Off", NULL }, { "On", NULL }, { NULL, NULL } }
#define PERCENTS { { "90%", NULL }, { "95%", NULL }, { "100%", NULL }, { "105%", NULL }, { "110%", NULL }, { "115%", NULL }, { "120%", NULL }, { NULL, NULL } }
#define CROPS                                                                                                                                     \
	{ { "0", NULL }, { "1", NULL }, { "2", NULL }, { "3", NULL }, { "4", NULL }, { "5", NULL }, { "6", NULL }, { "7", NULL }, { "8", NULL }, \
	  { "10", NULL }, { "12", NULL }, { "14", NULL }, { "16", NULL }, { "20", NULL }, { "24", NULL }, { NULL, NULL } }
#define CARDS(perGame) { { perGame, "Per Game" }, { "Shared", NULL }, { "Off", NULL }, { NULL, NULL } }

static struct retro_core_option_v2_definition optionDefinitions[] = {
	{ "arq_psx_mode", "Accuracy", NULL,
		"Exact times the CPU, GPU and DMA most closely. Balanced and Fast time them more coarsely, for speed. "
		"Applies when a game next starts.",
		NULL, "system", { { "Fast", NULL }, { "Balanced", NULL }, { "Exact", NULL }, { NULL, NULL } }, "Fast" },
	{ "arq_psx_cpu", "CPU Emulation", NULL,
		"The recompiler is much faster; the interpreter is there for checking a problem. Applies when a game "
		"next starts.",
		NULL, "system", { { "Recompiler", NULL }, { "Interpreter", NULL }, { NULL, NULL } }, "Recompiler" },
	{ "arq_psx_clock", "CPU Clock", NULL,
		"The CPU's speed against the real console's. Above 100% can smooth games that slow down; some "
		"games break.",
		NULL, "system",
		{ { "50%", NULL }, { "75%", NULL }, { "100%", NULL }, { "125%", NULL }, { "150%", NULL }, { "175%", NULL }, { "200%", NULL },
		  { "250%", NULL }, { "300%", NULL }, { "350%", NULL }, { "400%", NULL }, { NULL, NULL } },
		"100%" },
	{ "arq_psx_frame_skip", "Frame Skip", NULL,
		"Leaves out drawing frames to keep up: Auto when the sound is about to run short, or this many "
		"after each frame drawn. Fast and Balanced only, not in netplay.",
		NULL, "system", { { "Off", NULL }, { "Auto", NULL }, { "1", NULL }, { "2", NULL }, { "3", NULL }, { NULL, NULL } }, "Off" },
	{ "arq_psx_region", "Region", NULL, "Auto takes it from the disc. Applies when a game next starts.", NULL, "system",
		{ { "Auto", NULL }, { "NTSC-U", "NTSC-U (America)" }, { "NTSC-J", "NTSC-J (Japan)" }, { "PAL", "PAL (Europe)" }, { NULL, NULL } }, "Auto" },
	{ "arq_psx_bios", "BIOS", NULL,
		"The BIOS file in the system folder. Auto picks one for the game's region, or arqPSX's own open "
		"BIOS when there is none. Changing this restarts the running game immediately.",
		NULL, "system",
		{ { "Auto", NULL }, { "Open BIOS", NULL }, { "scph5501.bin", NULL }, { "scph5502.bin", NULL }, { "scph5500.bin", NULL }, { "scph7001.bin", NULL },
		  { "scph7002.bin", NULL }, { "scph7000.bin", NULL }, { "scph1001.bin", NULL }, { "scph1002.bin", NULL }, { "scph1000.bin", NULL },
		  { "scph101.bin", NULL }, { "scph102.bin", NULL }, { "scph100.bin", NULL }, { "psxonpsp660.bin", NULL }, { NULL, NULL } },
		"Auto" },
	{ "arq_psx_ram", "Console RAM", NULL,
		"8 MB as on a development console, for homebrew and debug builds. Applies when a game next starts.", NULL, "system",
		{ { "2 MB", NULL }, { "8 MB", NULL }, { NULL, NULL } }, "2 MB" },
	{ "arq_psx_fast_boot", "Fast Boot", NULL, "Skips the BIOS intro.", NULL, "system", OFF_ON, "Off" },

	{ "arq_psx_cd_read", "CD Read Speed", NULL,
		"Faster data loading. Audio and raw-sector streams keep normal timing. Applies when a game next starts.", NULL, "cdrom",
		{ { "1x", NULL }, { "2x", NULL }, { "3x", NULL }, { "4x", NULL }, { "6x", NULL }, { "8x", NULL }, { "16x", NULL }, { NULL, NULL } }, "1x" },
	{ "arq_psx_cd_seek", "CD Seek Speed", NULL, "Faster seeks between files. Instant removes the drive seek delay. Applies when a game next starts.", NULL, "cdrom",
		{ { "1x", NULL }, { "2x", NULL }, { "4x", NULL }, { "8x", NULL }, { "16x", NULL }, { "Instant", NULL }, { NULL, NULL } }, "1x" },
#ifdef ARQ_PSX_ARCHIVES
	{ "arq_psx_archives", "Archives", NULL,
		"How a disc in a .zip or .7z is read. In Place reads it from the archive as it is (a .7z, or a CHD "
		"inside, goes to RAM). RAM refuses a disc it has no room for; Compressed RAM needs about a quarter "
		"less. A CHD inside goes to RAM as it is.",
		NULL, "cdrom", { { "In Place", NULL }, { "RAM", NULL }, { "RAM, compressed", "Compressed RAM" }, { "Storage", NULL }, { NULL, NULL } }, "RAM" },
#endif
	{ "arq_psx_cd_preload", "Preload Disc into RAM", NULL,
		"Reads the whole disc image into memory first, for slow cards and drives. Applies when a game next "
		"starts.",
		NULL, "cdrom", OFF_ON, "Off" },
	{ "arq_psx_cd_audio", "CD Audio", NULL, "The disc's music and voices.", NULL, "cdrom", OFF_ON, "On" },

	{ "arq_psx_renderer", "Renderer", NULL,
		"Software matches the console. OpenGL and Vulkan draw on the GPU, with higher resolutions and the "
		"enhancements. Applies when a game next starts.",
		NULL, "video", { { "Software", NULL }, { "OpenGL", NULL }, { "Vulkan", NULL }, { NULL, NULL } }, "Software" },
	{ "arq_psx_draw_threads", "Software Renderer Threads", NULL,
		"2 draws on another core, faster in games that draw a lot; Auto does so only while the drawing holds "
		"the game up. Fast and Balanced, at 1x, only. Applies when a game next starts.",
		NULL, "video", { { "Auto", NULL }, { "1", NULL }, { "2", NULL }, { NULL, NULL } }, "Auto" },
	{ "arq_psx_colors", "Software Picture Depth", NULL,
		"24-bit shows movies in full color; 16-bit is less for the frontend to copy. Applies when a game next "
		"starts.",
		NULL, "video", { { "16-bit", NULL }, { "24-bit", NULL }, { NULL, NULL } }, "16-bit" },
	{ "arq_psx_progressive", "Progressive 480i", NULL,
		"Interlaced games shown as a full-height picture. Exact mode preserves the console's field rendering. "
		"Applies when a game next starts.", NULL, "video", OFF_ON, "Off" },
	{ "arq_psx_ntsc", "Force 60 Hz (NTSC)", NULL,
		"PAL games at NTSC timing. Most run faster, as on an NTSC console. Applies when a game next starts.", NULL, "video", OFF_ON, "Off" },
	{ "arq_psx_chroma", "Movie Chroma Smoothing", NULL,
		"Smooths the color blocks in 24-bit movies. Software needs Software Picture Depth at 24-bit.", NULL, "video", OFF_ON, "Off" },

	{ "arq_psx_resolution", "Internal Resolution", NULL,
		"Above 8x needs a large GPU. The software renderer goes up to 4x, drawing on all of the device's cores but "
		"one, and applies it when a game next starts.",
		NULL, "video",
		{ { "1x", NULL }, { "2x", NULL }, { "3x", NULL }, { "4x", NULL }, { "5x", NULL }, { "6x", NULL }, { "7x", NULL }, { "8x", NULL },
		  { "10x", NULL }, { "12x", NULL }, { "16x", NULL }, { NULL, NULL } },
		"1x" },
	{ "arq_psx_shader_accuracy", "Shader Accuracy", NULL,
		"OpenGL and Vulkan. Fast: colours and textures as the GPU interpolates them, much lighter for weak GPUs; "
		"a few edge pixels differ from the console.",
		NULL, "video", { { "Accurate", NULL }, { "Fast", NULL }, { NULL, NULL } }, "Accurate" },
	{ "arq_psx_gpu_only", "Draw on the GPU Only", NULL,
		"OpenGL and Vulkan. On: the CPU's drawing is left out, much faster on OpenGL and cooler on handhelds; what a game "
		"reads of VRAM comes back from the GPU (with the enhancements' colors), all of it for a save state, rewind or "
		"run-ahead, slowly if every frame. Auto: On until reading VRAM back costs over 1 ms a frame, then Off for the game. "
		"Off: the CPU draws each frame too, keeping VRAM as the console's for games that read it.",
		NULL, "video", { { "Auto", NULL }, { "On", NULL }, { "Off", NULL }, { NULL, NULL } }, "Auto" },
	{ "arq_psx_gl_thread", "OpenGL Renderer Thread", NULL,
		"OpenGL. On: the renderer draws on a thread and GL context of its own beside the emulation, sharing the "
		"frontend's where its EGL allows (Draw on the GPU Only needs it). Off: it draws in the frontend's own context, on "
		"the emulation's thread, for a frontend whose shared contexts misbehave.",
		NULL, "video", OFF_ON, "On" },
	{ "arq_psx_late_picture", "Picture a Frame Late", NULL,
		"Software renderer: shows each picture a frame late, so it's drawn while the next frame runs, for a frame more "
		"input lag. Upscaled: nearly twice the time to draw it. Always: at 1x too, the emulation not waiting for the "
		"drawing at each frame's end. Interlaced pictures and run-ahead show without the delay.",
		NULL, "video", { { "Off", NULL }, { "Upscaled", NULL }, { "Always", NULL }, { NULL, NULL } }, "Upscaled" },
	{ "arq_psx_filter", "Texture Filtering", NULL, "JINC2 is smoother; xBR keeps edges sharp.", NULL, "enhancements",
		{ { "Nearest", NULL }, { "Bilinear", NULL }, { "JINC2", NULL }, { "xBR", NULL }, { NULL, NULL } }, "Nearest" },
	{ "arq_psx_dither", "Dithering", NULL, "Scaled is finer at high resolutions.", NULL, "enhancements",
		{ { "Native", NULL }, { "Scaled", NULL }, { "Off", NULL }, { NULL, NULL } }, "Scaled" },
	{ "arq_psx_true_color", "True Color", NULL, "Smooth shading in full color, without dithering.", NULL, "enhancements", OFF_ON, "Off" },
	{ "arq_psx_msaa", "Multisample Anti-Aliasing", NULL, "Smooths polygon edges.", NULL, "enhancements",
		{ { "Off", NULL }, { "2x", NULL }, { "4x", NULL }, { "8x", NULL }, { NULL, NULL } }, "Off" },
	{ "arq_psx_downsample", "Supersampling", NULL,
		"Draws at the internal resolution and shows it scaled down to the console's, for smooth edges.", NULL, "enhancements", OFF_ON, "Off" },

	{ "arq_psx_pgxp", "PGXP", NULL,
		"Precise 3D: polygons without wobble. Memory + CPU follows more of the game's own math; it is slower "
		"and steadier.",
		NULL, "pgxp", { { "Off", NULL }, { "Memory", NULL }, { "Memory + CPU", NULL }, { NULL, NULL } }, "Off" },
	{ "arq_psx_pgxp_perspective", "Perspective-Correct Textures", NULL, "Textures without warping.", NULL, "pgxp", OFF_ON, "On" },
	{ "arq_psx_pgxp_cache", "Vertex Cache", NULL, "Finds more vertices; may misplace some.", NULL, "pgxp", OFF_ON, "Off" },
	{ "arq_psx_pgxp_depth", "Depth Buffer", NULL,
		"Fewer polygons drawn in the wrong order. Helps some games; others lose parts of the picture.", NULL, "pgxp", OFF_ON, "Off" },
	{ "arq_psx_pgxp_culling", "Culling", NULL, "Fewer missing small triangles.", NULL, "pgxp", OFF_ON, "Off" },

	{ "arq_psx_texture_replace", "Texture Replacement", NULL, "PNGs from system/arq_psx/textures/<game>.", NULL, "textures", OFF_ON, "Off" },
	{ "arq_psx_texture_preload", "Preload Replacements", NULL,
		"Loads them all when the game starts: no pause when one is first used, more memory.", NULL, "textures", OFF_ON, "Off" },
	{ "arq_psx_texture_dump", "Dump Textures", NULL, "Into system/arq_psx/texture-dump/<game>, for making replacements.", NULL, "textures",
		OFF_ON, "Off" },

	{ "arq_psx_widescreen", "Widescreen Hack", NULL, "3D scenes drawn wider. 2D parts stretch.", NULL, "display",
		{ { "Off", NULL }, { "16:9", NULL }, { "16:10", NULL }, { "18:9", NULL }, { "19:9", NULL }, { "20:9", NULL }, { "21:9", NULL },
		  { "32:9", NULL }, { NULL, NULL } },
		"Off" },
	{ "arq_psx_movie_4_3", "Keep Movies 4:3", NULL, "24-bit movies shown at 4:3 with the widescreen hack on.", NULL, "display", OFF_ON, "On" },
	{ "arq_psx_aspect", "Aspect Ratio", NULL, "Square Pixels shows each pixel 1:1.", NULL, "display",
		{ { "4:3", NULL }, { "16:9", NULL }, { "Native pixels", "Square Pixels (1:1)" }, { NULL, NULL } }, "4:3" },
	{ "arq_psx_rotation", "Screen Rotation", NULL, "For vertical games.", NULL, "display",
		{ { "Off", NULL }, { "90 clockwise", "90° Clockwise" }, { "180", "180°" }, { "90 counterclockwise", "90° Counterclockwise" }, { NULL, NULL } },
		"Off" },
	{ "arq_psx_crop", "Crop", NULL, "Overscan cuts the edges TVs hid; To Picture cuts to the area the game shows.", NULL, "display",
		{ { "Off", NULL }, { "Overscan", NULL }, { "Borders", "To Picture" }, { NULL, NULL } }, "Overscan" },
	{ "arq_psx_crop_top", "Crop Top (lines)", NULL, NULL, NULL, "display", CROPS, "0" },
	{ "arq_psx_crop_bottom", "Crop Bottom (lines)", NULL, NULL, NULL, "display", CROPS, "0" },
	{ "arq_psx_crop_left", "Crop Left (pixels)", NULL, NULL, NULL, "display", CROPS, "0" },
	{ "arq_psx_crop_right", "Crop Right (pixels)", NULL, NULL, NULL, "display", CROPS, "0" },

	{ "arq_psx_analog_start", "DualShock Starts in Analog", NULL, "Off starts in Digital mode for compatibility with older games. Applies when a game next starts.", NULL, "input", OFF_ON, "Off" },
	{ "arq_psx_analog_combo", "Analog Button Combo (L3+R3)", NULL,
		"Press L3 and R3 together to change the DualShock's mode. Choose an immediate press, a one-second hold, or disable the shortcut. Release before switching again.",
		NULL, "input", { { "On", "Instant" }, { "Hold 1 second", NULL }, { "Off", NULL }, { NULL, NULL } }, "On" },
	{ "arq_psx_multitap", "Multitap", NULL,
		"Players 1-4 on port 1, the next ones on port 2. Applies when a game next starts.", NULL, "input",
		{ { "Off", NULL }, { "Port 1", NULL }, { "Port 2", NULL }, { "Both", NULL }, { NULL, NULL } }, "Off" },
	{ "arq_psx_rumble_bias", "Rumble Bias", NULL, "The large motor's weakest strength.", NULL, "input",
		{ { "0%", NULL }, { "10%", NULL }, { "20%", NULL }, { "30%", NULL }, { "40%", NULL }, { "50%", NULL }, { NULL, NULL } }, "0%" },
	{ "arq_psx_deadzone", "Analog Deadzone", NULL, "The DualShock and Dual Analog sticks, the NeGcon twist and the Jogcon wheel.", NULL, "input",
		{ { "0%", NULL }, { "5%", NULL }, { "10%", NULL }, { "15%", NULL }, { "20%", NULL }, { "25%", NULL }, { "30%", NULL }, { NULL, NULL } },
		"0%" },
	{ "arq_psx_sensitivity", "Analog Sensitivity", NULL, NULL, NULL, "input",
		{ { "100%", NULL }, { "105%", NULL }, { "110%", NULL }, { "115%", NULL }, { "120%", NULL }, { "125%", NULL }, { "130%", NULL },
		  { "140%", NULL }, { "150%", NULL }, { NULL, NULL } },
		"100%" },
	{ "arq_psx_analog_dpad", "Left Stick as D-Pad", NULL, "On the digital pad, or a DualShock in digital mode.", NULL, "input", OFF_ON, "Off" },
	{ "arq_psx_control_swap", "Control Swap", NULL, "D-Pad / Left Stick: the D-pad moves the left stick all the way, and the left stick presses the D-pad.",
		NULL, "input", { { "Off", NULL }, { "D-Pad / Left Stick", NULL }, { NULL, NULL } }, "Off" },
	{ "arq_psx_swap_hotkeys", "Control Swap Hotkey", NULL,
		"Player 1 switches Control Swap with Start or Select held and the D-pad or L3. A short Start press on its own still presses Start.", NULL, "input",
		{ { "Start + D-Pad", NULL }, { "Start + L3", NULL }, { "Select + D-Pad", NULL }, { "Select + L3", NULL }, { "Off", NULL }, { NULL, NULL } },
		"Start + D-Pad" },
	{ "arq_psx_stick_calibration", "Stick Calibration", NULL,
		"Learns how far each controller's sticks really reach all the way round and evens them out to a full circle. Roll each stick slowly around its edge once.",
		NULL, "input", OFF_ON, "Off" },
	{ "arq_psx_stick_calibration_reset", "Reset Stick Calibration", NULL,
		"Forgets what Stick Calibration learned, for another controller, and goes back to Off.", NULL, "input",
		{ { "Off", NULL }, { "Reset", NULL }, { NULL, NULL } }, "Off" },

	{ "arq_psx_crosshair", "Light Gun Crosshair", NULL, NULL, NULL, "guns", OFF_ON, "On" },
	{ "arq_psx_guncon_scale", "Light Gun X Calibration", NULL, "Stretches the aim across, for a gun that hits off to the side.", NULL, "guns",
		PERCENTS, "100%" },
	{ "arq_psx_guncon_scale_y", "Light Gun Y Calibration", NULL, "Stretches the aim up and down.", NULL, "guns", PERCENTS, "100%" },

	{ "arq_psx_card1", "Memory Card 1", NULL,
		"Per Game is the frontend's save file for the game. Shared is one card for every game. Applies when a "
		"game next starts.",
		NULL, "cards", CARDS("Libretro save"), "Libretro save" },
	{ "arq_psx_card2", "Memory Card 2", NULL,
		"Per Game is a card file for the game in the save folder. Shared is one card for every game. Applies "
		"when a game next starts.",
		NULL, "cards", CARDS("Per game"), "Off" },
	{ NULL, NULL, NULL, NULL, NULL, NULL, { { NULL, NULL } }, NULL },
};

static struct retro_core_option_v2_category categories[] = {
	{ "system", "System", "Accuracy, the CPU, the region and BIOS." },
	{ "cdrom", "CD-ROM", "Disc speeds, preloading and CD audio." },
	{ "video", "Video", "The renderer and the picture it makes." },
	{ "enhancements", "Enhancements", "Filtering, dithering and anti-aliasing (OpenGL and Vulkan)." },
	{ "pgxp", "PGXP", "Precise 3D (OpenGL and Vulkan)." },
	{ "textures", "Textures", "Replacement and dumping (OpenGL and Vulkan)." },
	{ "display", "Display", "The picture's shape, widescreen, rotation and cropping." },
	{ "input", "Input", "The DualShock, multitap, rumble and sticks." },
	{ "guns", "Light Guns", "The GunCon and Justifier. Shown when one is plugged in." },
	{ "cards", "Memory Cards", "Which card files the game sees." },
	{ NULL, NULL, NULL },
};

static struct retro_core_options_v2 options = { categories, optionDefinitions };

static bool optionSet(const char* key, const char* value) {
	const char* v = optionValue(environ_cb, key);
	return v && !strcmp(v, value);
}

// Options that do nothing with the others' values hidden.
static bool showOptions(void) {
	bool gpu = !optionSet("arq_psx_renderer", "Software"), pgxp = gpu && !optionSet("arq_psx_pgxp", "Off");
	bool guns = !psx;
	for (int i = 0; i < 8; i++) guns |= padKind[i] == PAD_GUNCON || padKind[i] == PAD_JUSTIFIER;
	const struct {
		const char* key;
		bool show;
	} shown[] = {
		{ "arq_psx_draw_threads", !gpu && !optionSet("arq_psx_mode", "Exact") && optionSet("arq_psx_resolution", "1x") },
		{ "arq_psx_frame_skip", !optionSet("arq_psx_mode", "Exact") },
		{ "arq_psx_late_picture", !gpu },
		{ "arq_psx_colors", !gpu },
		{ "arq_psx_crop", !gpu },
		{ "arq_psx_shader_accuracy", gpu },
		{ "arq_psx_gpu_only", gpu },
		{ "arq_psx_gl_thread", optionSet("arq_psx_renderer", "OpenGL") },
		{ "arq_psx_filter", gpu },
		{ "arq_psx_dither", gpu },
		{ "arq_psx_true_color", gpu },
		{ "arq_psx_msaa", gpu },
		{ "arq_psx_downsample", gpu },
		{ "arq_psx_pgxp", gpu },
		{ "arq_psx_pgxp_perspective", pgxp },
		{ "arq_psx_pgxp_cache", pgxp },
		{ "arq_psx_pgxp_depth", pgxp },
		{ "arq_psx_pgxp_culling", pgxp },
		{ "arq_psx_texture_replace", gpu },
		{ "arq_psx_texture_preload", gpu && optionSet("arq_psx_texture_replace", "On") },
		{ "arq_psx_texture_dump", gpu },
		{ "arq_psx_movie_4_3", !optionSet("arq_psx_widescreen", "Off") },
		{ "arq_psx_crosshair", guns },
		{ "arq_psx_guncon_scale", guns },
		{ "arq_psx_guncon_scale_y", guns },
	};
	for (size_t i = 0; i < sizeof shown / sizeof *shown; i++) {
		struct retro_core_option_display display = { shown[i].key, shown[i].show };
		environ_cb(RETRO_ENVIRONMENT_SET_CORE_OPTIONS_DISPLAY, &display);
	}
	return true;
}

void retro_set_environment(retro_environment_t cb) {
	environ_cb = cb;
	static struct retro_log_callback logging;
	log_cb = cb(RETRO_ENVIRONMENT_GET_LOG_INTERFACE, &logging) ? logging.log : logf_;
	bool noGame = false;
	cb(RETRO_ENVIRONMENT_SET_SUPPORT_NO_GAME, &noGame);
#ifdef ARQ_PSX_ARCHIVES
	// RetroArch 1.22.2 extracts archives despite block_extract unless asked for their path
	static const struct retro_system_content_info_override archives[] = { { "zip|7z", true, false }, { NULL, false, false } };
	cb(RETRO_ENVIRONMENT_SET_CONTENT_INFO_OVERRIDE, (void*) archives);
#endif
	static struct retro_disk_control_callback disk = {
		setEject, getEject, getImageIndex, setImageIndex, getNumImages, replaceImage, addImage,
	};
	cb(RETRO_ENVIRONMENT_SET_DISK_CONTROL_INTERFACE, &disk);
	static const struct retro_controller_description pads[] = {
		{ "Default (DualShock)", PAD_DEFAULT },
		{ "DualShock", PAD_DUALSHOCK },
		{ "PlayStation Controller", PAD_DIGITAL },
		{ "Dual Analog", PAD_DUALANALOG },
		{ "PlayStation Mouse", PAD_MOUSE },
		{ "NeGcon", PAD_NEGCON },
		{ "GunCon", PAD_GUNCON },
		{ "Justifier", PAD_JUSTIFIER },
		{ "Pop'n Controller", PAD_POPN },
		{ "Densha de Go! Controller", PAD_TRAIN },
		{ "Jogcon", PAD_JOGCON },
	};
	static const struct retro_controller_info ports[] = {
		{ pads, 11 }, { pads, 11 }, { pads, 11 }, { pads, 11 }, { pads, 11 }, { pads, 11 }, { pads, 11 }, { pads, 11 }, { NULL, 0 },
	};
	cb(RETRO_ENVIRONMENT_SET_CONTROLLER_INFO, (void*) ports);
	optionsGive(cb, &options);
	static struct retro_core_options_update_display_callback update = { showOptions };
	cb(RETRO_ENVIRONMENT_SET_CORE_OPTIONS_UPDATE_DISPLAY_CALLBACK, &update);
}

void retro_set_video_refresh(retro_video_refresh_t cb) { video_cb = cb; }
void retro_set_audio_sample(retro_audio_sample_t cb) {}
void retro_set_audio_sample_batch(retro_audio_sample_batch_t cb) { audio_batch_cb = cb; }
void retro_set_input_poll(retro_input_poll_t cb) { input_poll_cb = cb; }
void retro_set_input_state(retro_input_state_t cb) { input_state_cb = cb; }
static void setKind(struct Pad* d, unsigned kind) {
	d->dualShock = kind == PAD_DEFAULT || kind == PAD_DUALSHOCK;
	d->mouse = kind == PAD_MOUSE;
	d->negcon = kind == PAD_NEGCON;
	d->gun = kind == PAD_GUNCON;
	d->justifier = kind == PAD_JUSTIFIER;
	d->jogcon = kind == PAD_JOGCON;
	d->dualAnalog = kind == PAD_DUALANALOG;
}

static bool analogStart(void) {
	const char* value = optionValue(environ_cb, "arq_psx_analog_start");
	return value && strcmp(value, "Off");
}

static void padModeMessage(unsigned port, const struct Pad* d) {
	char text[96];
	const char* kind = d->dualShock ? "DualShock" : d->dualAnalog ? "Dual Analog" : "PlayStation Controller";
	const char* mode = d->dualAnalog || (d->dualShock && d->analogMode) ? "Analog" : "Digital";
	snprintf(text, sizeof text, "Port %u: %s %s mode", port + 1, kind, mode);
	showMessage(text, 180);
	analogSeen[port] = d->dualShock;
	analogWas[port] = d->analogMode;
}

// Each player's controller: a DualShock unless another is chosen.
void retro_set_controller_port_device(unsigned port, unsigned device) {
	if (port >= 8) return;
	bool changed = padKind[port] != device;
	padKind[port] = device;
	powerNotch[port] = brakeNotch[port] = 0;
	struct Pad* d = psx ? sioPlayer(psx, (int) port) : NULL;
	if (d) {
		if (changed) {
			// A different controller is a new pad, not the previous one's mode/lock
			// and partially shifted reply. Finish the old transaction disconnected.
			bool dtr = d->dtr;
			memset(d, 0, sizeof *d);
			d->dtr = dtr;
			d->phase = dtr ? -1 : 0;
			d->analogMode = analogStart();
			memset(d->axes, 128, sizeof d->axes);
			memset(d->rumbleMap, 0xFF, sizeof d->rumbleMap);
			d->daRumble = true;
			analogHeld[port] = 0;
			analogSeen[port] = false;
		}
		setKind(d, device);
		if (changed && (d->dualShock || d->dualAnalog || device == PAD_DIGITAL)) padModeMessage(port, d);
	}
	showOptions();
}

void retro_init(void) {
	// Discs read as the PlayStation reads them (also for the app's achievements before a game loads)
	discSetPlayStation(true);
}

void retro_deinit(void) {}

// The first BIOS found for the disc's region, in the system folder; else the built-in open one.
static void loadBios(char region) {
	static const char* const america[] = { "scph5501.bin", "SCPH5501.BIN", "scph7001.bin", "scph1001.bin", "SCPH1001.BIN", "scph101.bin", "scph7003.bin", NULL };
	static const char* const europe[] = { "scph5502.bin", "SCPH5502.BIN", "scph7002.bin", "scph1002.bin", "SCPH1002.BIN", "scph102.bin", NULL };
	static const char* const japan[] = { "scph5500.bin", "SCPH5500.BIN", "scph7000.bin", "scph1000.bin", "SCPH1000.BIN", "scph100.bin", NULL };
	static const char* const any[] = { "psxonpsp660.bin", "PSXONPSP660.BIN", "scph5501.bin", "scph5502.bin", "scph5500.bin", NULL };
	const char* dir = NULL;
	const char* selected = optionValue(environ_cb, "arq_psx_bios");
	snprintf(activeBios, sizeof activeBios, "%s", selected ? selected : "Auto");
	const char* chosen[2] = { activeBios, NULL };
	if (chosen[0] && !strcmp(chosen[0], "Auto")) chosen[0] = NULL;
	if (!environ_cb(RETRO_ENVIRONMENT_GET_SYSTEM_DIRECTORY, &dir) || !dir || (chosen[0] && !strcmp(chosen[0], "Open BIOS"))) {
		psxOpenBios(psx);
		log_cb(RETRO_LOG_INFO, "arqPSX: open BIOS\n");
		return;
	}
	const char* const* lists[3] = { chosen, region == 'E' ? europe : region == 'I' ? japan : america, any };
	for (int l = 0; l < 3; l++) {
		for (int i = 0; lists[l][i]; i++) {
			char path[4096];
			snprintf(path, sizeof path, "%s/%s", dir, lists[l][i]);
			if (psxLoadBios(psx, path)) {
				log_cb(RETRO_LOG_INFO, "arqPSX: BIOS %s\n", path);
				return;
			}
		}
	}
	psxOpenBios(psx);
	log_cb(RETRO_LOG_WARN, "arqPSX: no BIOS in the system folder (scph5501.bin, scph5502.bin, scph5500.bin, ...), so the open BIOS\n");
}

static int cdSpeed(const char* key, bool seek) {
	const char* value = optionValue(environ_cb, key);
	if (seek && value && !strcmp(value, "Instant")) return 0;
	int speed = value ? atoi(value) : 1;
	// Accept legacy configurations returned by frontends after removing 10x from the menu.
	if (!seek && speed == 10) speed = 16;
	return speed >= 1 && speed <= 16 ? speed : 1;
}

static bool isOn(const char* key) {
	const char* value = optionValue(environ_cb, key);
	return value && !strcmp(value, "On");
}

// The widescreen hack's ratios, and the GTE's X scale for each (Q16, Beetle PSX's)
static const struct { const char* name; float ratio; int32_t q16; } widescreens[] = {
	{ "16:9", 16.0f / 9.0f, 49152 }, { "16:10", 16.0f / 10.0f, 52429 }, { "18:9", 18.0f / 9.0f, 43254 }, { "19:9", 19.0f / 9.0f, 41288 },
	{ "20:9", 20.0f / 9.0f, 39322 }, { "21:9", 21.0f / 9.0f, 36045 }, { "32:9", 32.0f / 9.0f, 24249 },
};

static int widescreen(void) {
	const char* value = optionValue(environ_cb, "arq_psx_widescreen");
	for (int i = 0; value && i < (int) (sizeof widescreens / sizeof *widescreens); i++) {
		if (!strcmp(value, widescreens[i].name)) return i;
	}
	return -1;
}

// The picture's aspect ratio for a width by height picture (the widescreen hack's, when it's on).
static float aspect(int width, int height) {
	int wide = widescreen();
	const char* movie = optionValue(environ_cb, "arq_psx_movie_4_3");
	bool movie43 = (psx->gpu.displayMode & 0x10) && !(movie && !strcmp(movie, "Off"));
	if (wide >= 0 && !movie43) return widescreens[wide].ratio;
	const char* value = optionValue(environ_cb, "arq_psx_aspect");
	if (value && !strcmp(value, "16:9")) return 16.0f / 9.0f;
	if (value && !strcmp(value, "Native pixels")) return (float) width / (float) height;
	return 4.0f / 3.0f;
}

static void glOptionsAt(struct Glr* glr, void* options) {
	glrOptions(glr, (int) (intptr_t) options);
}

static void glTexrepAt(struct Glr* glr, void* t) {
	glrTexrep(glr, t);
}

// Texture replacement and dumping: the system folder's arq_psx/textures/<game> and
// arq_psx/texture-dump/<game>, set again when the options change.
static void textureFolders(void) {
	static int was = -1;
	bool replace = isOn("arq_psx_texture_replace"), dump = isOn("arq_psx_texture_dump"), preload = isOn("arq_psx_texture_preload");
	int now = replace | dump << 1 | preload << 2;
	const char* dir = NULL;
	if (now == was || !environ_cb(RETRO_ENVIRONMENT_GET_SYSTEM_DIRECTORY, &dir) || !dir) return;
	was = now;
	const char* name = strrchr(gamePath, '/') ? strrchr(gamePath, '/') + 1 : gamePath;
	// (a disc read from an archive, "Game.zip#Game.cue": the image's own name)
	if (strrchr(name, '#')) name = strrchr(name, '#') + 1;
	int length = strrchr(name, '.') ? (int) (strrchr(name, '.') - name) : (int) strlen(name);
	char replaceDir[4096], dumpDir[4096];
	snprintf(replaceDir, sizeof replaceDir, "%s/arq_psx/textures/%.*s", dir, length, name);
	snprintf(dumpDir, sizeof dumpDir, "%s/arq_psx/texture-dump/%.*s", dir, length, name);
	gpuGlPost(psx, glTexrepAt, texrepCreate(replace ? replaceDir : NULL, dump ? dumpDir : NULL, preload));
	if (dump) log_cb(RETRO_LOG_INFO, "arqPSX: textures dumped to %s\n", dumpDir);
}

// The GL renderer's drawing options.
static void pictureWhereShown(void);

static void glOptions(void) {
	if (!psx || !psx->gpuGl) return;
	textureFolders();
	const char* filter = optionValue(environ_cb, "arq_psx_filter");
	const char* dither = optionValue(environ_cb, "arq_psx_dither");
	int options = (filter && !strcmp(filter, "Bilinear") ? GLR_BILINEAR : 0) | (filter && !strcmp(filter, "JINC2") ? GLR_JINC2 : 0) | (filter && !strcmp(filter, "xBR") ? GLR_XBR : 0) | (!dither || !strcmp(dither, "Scaled") ? GLR_SCALED_DITHER : 0) |
	              (dither && !strcmp(dither, "Off") ? GLR_NO_DITHER : 0) | (isOn("arq_psx_true_color") ? GLR_TRUE_COLOR | GLR_NO_DITHER : 0) |
	              (isOn("arq_psx_chroma") ? GLR_CHROMA : 0) | (isOn("arq_psx_downsample") ? GLR_DOWNSAMPLE : 0) |
	              (isOn("arq_psx_pgxp_depth") ? GLR_DEPTH : 0) | (isOn("arq_psx_texture_replace") ? GLR_HIGH_TEXTURES : 0) |
	              (optionSet("arq_psx_shader_accuracy", "Fast") ? GLR_FAST : 0);
	const char* msaa = optionValue(environ_cb, "arq_psx_msaa");
	int samples = msaa ? atoi(msaa) : 0;
	options |= (samples == 2 ? 1 : samples == 4 ? 2 : samples == 8 ? 3 : 0) << GLR_MSAA_SHIFT;
	gpuGlPost(psx, glOptionsAt, (void*) (intptr_t) options);
	// GPU only is allowed only where the renderer has a thread of its own, which can read VRAM back whenever
	// a state is saved. That rules out the frontend's own GL context, which is current only in retro_run.
	// The renderer needs a context or device of its own, which reads VRAM back whenever asked.
	const char* only = optionValue(environ_cb, "arq_psx_gpu_only");
	psx->gpuOnlyAuto = !only || !strcmp(only, "Auto");
	bool const wanted = !only || strcmp(only, "Off") != 0;
	gpuSetGpuOnly(psx, wanted && !(psx->gpuOnlyAuto && psx->gpuOnlyGaveUp) && (shared || hw.context_type == RETRO_HW_CONTEXT_VULKAN));
	pictureWhereShown();
}

static void gfxLogged(void* user, const char* message) {
	log_cb(RETRO_LOG_WARN, "arqPSX: gfx: %s\n", message);
}

static void deviceName(struct Glr* glr, void* name) {
	snprintf(name, 256, "%s", gfxCaps(glrDevice(glr))->renderer);
}

// A 24-bit picture (XRGB8888) with its color smoothed: each pixel's brightness with its and its
// neighbours' color (BT.601), as the GL renderer's picture does it.
static const uint8_t* smoothChroma(const uint8_t* frame, int w, int h, int* pitchIo) {
	int pitch = *pitchIo;
	static uint32_t out[576 * 768];
	for (int y = 0; y < h; y++) {
		const uint32_t* row = (const uint32_t*) (frame + (size_t) y * pitch);
		const uint32_t* up = (const uint32_t*) (frame + (size_t) (y ? y - 1 : y) * pitch);
		const uint32_t* down = (const uint32_t*) (frame + (size_t) (y + 1 < h ? y + 1 : y) * pitch);
		for (int x = 0; x < w; x++) {
			uint32_t n[5] = { row[x], row[x ? x - 1 : x], row[x + 1 < w ? x + 1 : x], up[x], down[x] };
			int sum[3] = { 0, 0, 0 }, c[3];
			for (int k = 0; k < 3; k++) {
				c[k] = (int) (n[0] >> (16 - 8 * k) & 255);
				sum[k] = c[k] * 4;
				for (int i = 1; i < 5; i++) sum[k] += (int) (n[i] >> (16 - 8 * k) & 255);
			}
			int luma = (299 * (c[0] - sum[0] / 8) + 587 * (c[1] - sum[1] / 8) + 114 * (c[2] - sum[2] / 8)) / 1000;
			uint32_t p = 0;
			for (int k = 0; k < 3; k++) {
				int v = sum[k] / 8 + luma;
				p |= (uint32_t) (v < 0 ? 0 : v > 255 ? 255 : v) << (16 - 8 * k);
			}
			out[y * 768 + x] = p;
		}
	}
	*pitchIo = 768 * 4;
	return (const uint8_t*) out;
}

// The frontend turns the picture (libretro's rotations are counterclockwise); the aspect ratio stays
// the picture's own, which the frontend turns with it.
static unsigned rotationSet = ~0u;  // the rotation asked of the frontend for this game (~0: none yet)

static void rotation(void) {
	const char* value = optionValue(environ_cb, "arq_psx_rotation");
	unsigned r = !value ? 0 : !strcmp(value, "90 clockwise") ? 3 : !strcmp(value, "180") ? 2 : !strcmp(value, "90 counterclockwise") ? 1 : 0;
	if (r != rotationSet && environ_cb(RETRO_ENVIRONMENT_SET_ROTATION, &r)) rotationSet = r;
}

// Frame skip's Auto: the frontend's sound buffer running low. Never in netplay, where it would
// leave the players' VRAM different.
static bool soundActive, soundShort, netplaySeen;
static unsigned soundFull = 100;

static void soundBufferStatus(bool active, unsigned occupancy, bool underrunLikely) {
	soundActive = active;
	soundFull = occupancy;
	soundShort = underrunLikely;
}

static void frameSkip(void) {
	const char* value = optionValue(environ_cb, "arq_psx_frame_skip");
	int n = !value || !strcmp(value, "Off") ? 0 : !strcmp(value, "Auto") ? -1 : atoi(value);
	struct retro_audio_buffer_status_callback status = { n < 0 ? soundBufferStatus : NULL };
	if (!environ_cb(RETRO_ENVIRONMENT_SET_AUDIO_BUFFER_STATUS_CALLBACK, &status) && n < 0) n = 0;
	if (psx->mode == MODE_EXACT || netplaySeen) n = 0;
	psx->frameSkip = n;
	if (!n) {
		psx->skipActive = psx->skipPrimitive = psx->skippedAny = false;
		psx->shownDrawn = true;
	}
}

// The options that take effect at once.
static void liveOptions(void) {
	// Reset Stick Calibration acts as it's set, then goes back to Off (or, where the frontend can't do
	// that, acts again only after being set to Off).
	static bool resetSet;
	const char* value = optionValue(environ_cb, "arq_psx_stick_calibration_reset");
	bool const reset = value && !strcmp(value, "Reset");
	if (reset && !resetSet) {
		struct retro_variable off = { "arq_psx_stick_calibration_reset", "Off" };
		environ_cb(RETRO_ENVIRONMENT_SET_VARIABLE, &off);
		stickCalibrationReset();
		showMessage("Stick calibration reset: roll each stick slowly around its edge once", 300);
	}
	resetSet = reset;
	rotation();
	frameSkip();
	const char* late = optionValue(environ_cb, "arq_psx_late_picture");
	psx->pictureLateAll = late && !strcmp(late, "Always");
	psx->pictureLate = psx->pictureLateAll || !late || !strcmp(late, "Upscaled") || !strcmp(late, "On");
	glOptions();
	static const char* const crops[4] = { "arq_psx_crop_top", "arq_psx_crop_bottom", "arq_psx_crop_left", "arq_psx_crop_right" };
	for (int i = 0; i < 4; i++) {
		const char* value = optionValue(environ_cb, crops[i]);
		int n = value ? atoi(value) : 0;
		if (i < 2) psx->cropLines[i] = n;
		else psx->cropDots[i - 2] = n;
	}
	const char* audio = optionValue(environ_cb, "arq_psx_cd_audio");
	psx->cdMute = audio && !strcmp(audio, "Off");
	const char* clock = optionValue(environ_cb, "arq_psx_clock");
	psx->cpuClock = clock && atoi(clock) >= 50 ? atoi(clock) : 100;
	int wide = widescreen();
	GTE_SetWidescreen(wide >= 0 ? widescreens[wide].q16 : 0);
	char modes[64] = "";
	const char* pgxp = optionValue(environ_cb, "arq_psx_pgxp");
	if (pgxp && strcmp(pgxp, "Off")) {
		snprintf(modes, sizeof modes, "%s%s%s%s", !strcmp(pgxp, "Memory") ? "memory" : "cpu",
		         isOn("arq_psx_pgxp_cache") ? ",cache" : "", optionValue(environ_cb, "arq_psx_pgxp_perspective") && !strcmp(optionValue(environ_cb, "arq_psx_pgxp_perspective"), "Off") ? "" : ",perspective",
		         isOn("arq_psx_pgxp_culling") ? ",culling" : "");
	}
	psxPgxp(modes);
	// Change ROMs at a frame boundary, then reset the CPU and flush translated BIOS
	// code. Keep the loaded disc and memory cards; they belong to the running game.
	const char* bios = optionValue(environ_cb, "arq_psx_bios");
	if (!bios) bios = "Auto";
	if (activeBios[0] && strcmp(activeBios, bios)) {
		loadBios(psx->region);
		retro_reset();
		showMessage("BIOS changed: game restarted", 180);
	}
}

// Cards in files of their own, in the save folder: the game's name.N.mcr, or arq_psx-shared.N.mcr
// (card 1 is the frontend's save RAM unless set otherwise). Written a second after the game last
// wrote to them.
static void openCard(int n, const char* game) {
	const char* setting = optionValue(environ_cb, n ? "arq_psx_card2" : "arq_psx_card1");
	struct Memcard* c = &psx->sio.card[n];
	cardPath[n][0] = 0;
	cardWait[n] = 0;
	if (!setting || !strcmp(setting, "Libretro save")) return;
	if (!strcmp(setting, "Off")) {
		c->present = false;
		return;
	}
	const char* dir = NULL;
	if (!environ_cb(RETRO_ENVIRONMENT_GET_SAVE_DIRECTORY, &dir) || !dir) return;
	if (!strcmp(setting, "Shared")) {
		snprintf(cardPath[n], sizeof cardPath[n], "%s/arq_psx-shared.%d.mcr", dir, n + 1);
	} else {
		const char* name = strrchr(game, '/') ? strrchr(game, '/') + 1 : game;
		int length = strrchr(name, '.') ? (int) (strrchr(name, '.') - name) : (int) strlen(name);
		snprintf(cardPath[n], sizeof cardPath[n], "%s/%.*s.%d.mcr", dir, length, name, n + 1);
	}
	sioFormatCard(c);
	FILE* f = fopen(cardPath[n], "rb");
	if (f) {
		if (fread(c->data, 1, sizeof c->data, f) != sizeof c->data) sioFormatCard(c);
		fclose(f);
	}
}

static void saveCard(int n) {
	cardWait[n] = 0;
	FILE* f = fopen(cardPath[n], "wb");
	if (!f) {
		log_cb(RETRO_LOG_ERROR, "arqPSX: can't write %s\n", cardPath[n]);
		return;
	}
	fwrite(psx->sio.card[n].data, 1, sizeof psx->sio.card[n].data, f);
	fclose(f);
}

static void cardFrame(void) {
	for (int n = 0; n < 2; n++) {
		struct Memcard* c = &psx->sio.card[n];
		if (!cardPath[n][0]) continue;
		if (c->dirty) {
			c->dirty = false;
			cardWait[n] = 60;
		} else if (cardWait[n] && !--cardWait[n]) {
			saveCard(n);
		}
	}
}

static bool hasExtension(const char* path, const char* ext) {
	size_t n = strlen(path), e = strlen(ext);
	return n > e && !strcasecmp(path + n - e, ext);
}

static void* glProc(const char* name) {
	return (void*) hw.get_proc_address(name);
}

static int scaleOption(void) {
	const char* resolution = optionValue(environ_cb, "arq_psx_resolution");
	return resolution ? atoi(resolution) : 1;
}

static unsigned showFb;
// The renderer thread's wrapper for what's attached to the frontend's framebuffer (shared). It's made
// again for each picture and goes away with the renderer's device.
static GfxTexture* frontendTarget;
static struct {
	void (*GenFramebuffers)(int, unsigned*);
	void (*DeleteFramebuffers)(int, const unsigned*);
	void (*BindFramebuffer)(unsigned, unsigned);
	void (*FramebufferTexture2D)(unsigned, unsigned, unsigned, unsigned, int);
	void (*BlitFramebuffer)(int, int, int, int, int, int, int, int, unsigned, unsigned);
	void* (*FenceSync)(unsigned, unsigned);
	void (*WaitSync)(void*, unsigned, uint64_t);
	void (*DeleteSync)(void*);
	void (*Flush)(void);
	void (*GetFramebufferAttachmentParameteriv)(unsigned, unsigned, unsigned, int*);
} fgl;

#define FGL(name) (*(void**) &fgl.name = glProc("gl" #name), fgl.name != NULL)

static bool loadShowGl(void) {
	return FGL(GenFramebuffers) && FGL(DeleteFramebuffers) && FGL(BindFramebuffer) && FGL(FramebufferTexture2D) &&
	       FGL(BlitFramebuffer) && FGL(FenceSync) && FGL(WaitSync) && FGL(DeleteSync) && FGL(Flush) &&
	       FGL(GetFramebufferAttachmentParameteriv);
}

// Makes the renderer's device: gfx's GL on the shared context, made current where the renderer runs, or
// on the frontend's context, which is current already.
static GfxDevice* glMake(void* user, char* error, size_t errorSize) {
	struct GfxGlOptions const options = { .getProcAddress = glProc, .log = gfxLogged, .cacheDirectory = glesCacheDirectory() };
	return egl ? gfxEglDevice(egl, &options, error, errorSize) : gfxGlCreate(&options, error, errorSize);
}

static void glForget(struct Glr* glr, void* arg) {
	glrForget(glr);
}

static void glDrop(void* user, GfxDevice* device) {
	frontendTarget = NULL;
	gfxDestroy(device);
	if (egl) gfxEglRelease(egl);
}

// Ends gfx's turn at each picture on the shared context. The frontend's context only fences the picture
// there (pictureShared), and the turn's streams can only be reused once the turn ends. In the frontend's
// own context, gfxGlPresent ends the turn.
static void glFrame(void* user, GfxDevice* device, void* renderer) {
	gfxFlush(device);
}

// Whether the renderer may have a thread and context of its own (OpenGL Renderer Thread).
static bool glThreadOption(void) {
	return !optionSet("arq_psx_gl_thread", "Off");
}
static bool glThreaded;

// Starts the GPU renderer in the frontend's context, from VRAM as it is. If the option and EGL allow, it
// gets a thread of its own and a context sharing the frontend's (shared). Otherwise it uses the frontend's.
static void glStart(void) {
	char error[256] = "";
	glThreaded = glThreadOption();
	host = (struct GfxHost) { glMake, glDrop, NULL, glFrame, NULL };
	egl = glThreaded && loadShowGl() ? gfxEglCreateShared(glProc, error, sizeof error) : NULL;
	shared = egl && gpuGlStart(psx, &host, glScale, true, error, sizeof error);
	if (!shared) {
		gfxEglDestroy(egl);
		egl = NULL;
		host.frame = NULL;
		if (!gpuGlStart(psx, &host, glScale, false, error, sizeof error)) {
			log_cb(RETRO_LOG_ERROR, "arqPSX: OpenGL renderer: %s; the software renderer's picture is shown\n", error);
			return;
		}
	} else {
		fgl.GenFramebuffers(1, &showFb);
	}
	char name[256];
	gpuGlRun(psx, deviceName, name);
	log_cb(RETRO_LOG_INFO, "arqPSX: OpenGL renderer on %s at %dx%s\n", name, glScale, shared ? ", on a thread of its own" : "");
	glOptions();
}

// The frontend has made the context, or made it again, so the GPU renderer starts in it.
static void hwReset(void) {
	glScale = scaleOption();
	glStart();
}

// Stops the renderer (catching VRAM up) and frees its shared context and the framebuffer made for it in the
// frontend's context.
static void glStop(void) {
	if (psx) gpuGlStop(psx);
	gfxEglDestroy(egl);
	egl = NULL;
	if (showFb) fgl.DeleteFramebuffers(1, &showFb);
	showFb = 0;
	shared = false;
}

static void hwDestroy(void) {
	glStop();
}

// The frontend's Vulkan device. gfx's Vulkan runs on it, and the picture is handed over with set_image
// (gfxVkShow).
static const struct retro_hw_render_interface_vulkan* vulkan;

static GfxDevice* vulkanMake(void* user, char* error, size_t errorSize) {
	return gfxVkCreateLibretro(vulkan, &(struct GfxVkOptions) { .cacheDirectory = glesCacheDirectory(), .log = gfxLogged }, error, errorSize);
}

static void vulkanDrop(void* user, GfxDevice* device) {
	gfxDestroy(device);
}

static void vulkanReset(void) {
	shared = false;
	if (!environ_cb(RETRO_ENVIRONMENT_GET_HW_RENDER_INTERFACE, (void*) &vulkan) || !vulkan ||
	    vulkan->interface_type != RETRO_HW_RENDER_INTERFACE_VULKAN || vulkan->interface_version != RETRO_HW_RENDER_INTERFACE_VULKAN_VERSION) {
		log_cb(RETRO_LOG_ERROR, "arqPSX: the frontend's Vulkan interface is missing or of another version\n");
		vulkan = NULL;
		return;
	}
	char error[256] = "";
#ifdef ARQPSX_DIAGNOSTICS
	glrLogFile = fopen("/tmp/arqpsx-render-trace.log", "w");
#endif
	glScale = scaleOption();
	host = (struct GfxHost) { vulkanMake, vulkanDrop, NULL, NULL, NULL };
	// The frontend's device can be used from any thread, so the renderer gets a thread of its own
	if (!gpuGlStart(psx, &host, glScale, true, error, sizeof error)) {
#ifdef ARQPSX_DIAGNOSTICS
		if (glrLogFile) { fclose(glrLogFile); glrLogFile = NULL; }
#endif
		log_cb(RETRO_LOG_ERROR, "arqPSX: Vulkan renderer: %s; the software renderer's picture is shown\n", error);
		return;
	}
	char name[256];
	gpuGlRun(psx, deviceName, name);
	log_cb(RETRO_LOG_INFO, "arqPSX: Vulkan renderer on %s at %dx\n", name, glScale);
	glOptions();
}

static void vulkanDestroy(void) {
	if (psx) gpuGlStop(psx);
	vulkan = NULL;
}

static bool askVulkan(void) {
	hw = (struct retro_hw_render_callback) { 0 };
	hw.context_type = RETRO_HW_CONTEXT_VULKAN;
	hw.version_major = VK_API_VERSION_1_0;
	hw.context_reset = vulkanReset;
	hw.context_destroy = vulkanDestroy;
	if (!environ_cb(RETRO_ENVIRONMENT_SET_HW_RENDER, &hw)) {
		hw.context_type = RETRO_HW_CONTEXT_NONE;
		return false;
	}
	// If the frontend lets the core have a say, ask for a device with the features gfx draws better with
	struct retro_hw_render_context_negotiation_interface support = { RETRO_HW_RENDER_CONTEXT_NEGOTIATION_INTERFACE_VULKAN, 0 };
	if (environ_cb(RETRO_ENVIRONMENT_GET_HW_RENDER_CONTEXT_NEGOTIATION_INTERFACE_SUPPORT, &support) && support.interface_version >= 2) {
		static const VkApplicationInfo app = { VK_STRUCTURE_TYPE_APPLICATION_INFO, NULL, "arqPSX", 1, "arqPSX", 1, VK_API_VERSION_1_1 };
		environ_cb(RETRO_ENVIRONMENT_SET_HW_RENDER_CONTEXT_NEGOTIATION_INTERFACE, (void*) gfxVkNegotiation(&app));
	}
	return true;
}

// A context like the frontend's: GLES 3.0, or a 3.3 core profile (it runs GLSL ES 3.00 shaders).
static bool askContext(void) {
	unsigned preferred = RETRO_HW_CONTEXT_NONE;
	environ_cb(RETRO_ENVIRONMENT_GET_PREFERRED_HW_RENDER, &preferred);
	bool core = preferred == RETRO_HW_CONTEXT_OPENGL_CORE || preferred == RETRO_HW_CONTEXT_OPENGL;
	hw = (struct retro_hw_render_callback) { 0 };
	hw.context_type = core ? RETRO_HW_CONTEXT_OPENGL_CORE : RETRO_HW_CONTEXT_OPENGLES3;
	hw.version_major = 3;
	hw.version_minor = core ? 3 : 0;
	hw.context_reset = hwReset;
	hw.context_destroy = hwDestroy;
	hw.bottom_left_origin = true;
	if (environ_cb(RETRO_ENVIRONMENT_SET_HW_RENDER, &hw)) return true;
	hw.context_type = core ? RETRO_HW_CONTEXT_OPENGLES3 : RETRO_HW_CONTEXT_OPENGL_CORE;
	hw.version_minor = core ? 0 : 3;
	if (environ_cb(RETRO_ENVIRONMENT_SET_HW_RENDER, &hw)) return true;
	hw.context_type = RETRO_HW_CONTEXT_NONE;
	return false;
}

// Whether the picture went to the frontend: with Vulkan, only once an image is set.
static bool pictureGiven;

// Runs where the renderer's device is and gives the picture to the frontend. On Vulkan it's drawn into
// gfxVkPicture's image and handed over with set_image. On GL it's drawn into the frontend's framebuffer
// through gfxGlScreen, flipped to bottom row first.
static void show(struct Glr* glr, void* arg) {
	GfxDevice* d = glrDevice(glr);
	int w, h;
	glrPictureSize(glr, &w, &h);
	if (hw.context_type == RETRO_HW_CONTEXT_VULKAN) {
		GfxTexture* image = vulkan ? gfxVkPicture(d, w, h, GFX_FORMAT_RGBA8) : NULL;
		pictureGiven = image != NULL;
		if (image) {
#ifdef ARQPSX_DIAGNOSTICS
			static unsigned diagnosticFrames;
			if (diagnosticFrames < 8) {
				GfxTexture* picture = gfxCreateTexture(d, &(struct GfxTextureInfo) { w, h, GFX_FORMAT_RGBA8, GFX_TEXTURE_SAMPLED | GFX_TEXTURE_TARGET, 1 });
				if (picture) {
					unsigned frame = diagnosticFrames++;
					glrPictureInto(glr, picture);
					gfxCopyTexture(d, image, 0, 0, picture, 0, 0, w, h);
					const uint16_t* cpuVram = gpuVram(psx);
					glrDiagnosticCapture(glr, picture, image, cpuVram, frame);
					gfxDestroyTexture(d, picture);
				} else glrPictureInto(glr, image);
			} else glrPictureInto(glr, image);
			gfxVkShow(d, image);
#else
			glrPictureInto(glr, image);
			gfxVkShow(d, image);
#endif
		}
		return;
	}
	GfxTexture* screen = gfxGlScreen(d, (unsigned) hw.get_current_framebuffer(), w, h);
	if (screen) {
		glrPictureInto(glr, screen);
		gfxGlPresent(d);
	}
}

struct SharedPicture {
	// From the frontend: its framebuffer's color attachment (0 if there's none the renderer can draw
	// into), the picture's size, and a fence after the frontend's work so far.
	unsigned attachment;
	bool renderbuffer;
	int width, height;
	void* wait;
	// From the renderer: the picture's texture when there's no attachment (for the frontend to copy), and
	// a fence after the picture.
	unsigned texture;
	void* sync;
};

// Runs on the renderer's thread and draws the picture straight into what's attached to the frontend's
// framebuffer. Framebuffers aren't shared between contexts, but textures and renderbuffers are. It first
// waits for the frontend's work so far, which read the last picture. With no attachment, it draws into a
// texture of its own.
static void pictureShared(struct Glr* glr, void* arg) {
	struct SharedPicture* picture = arg;
	GfxDevice* d = glrDevice(glr);
	gfxGlWait(d, picture->wait);
	if (frontendTarget) gfxDestroyTexture(d, frontendTarget);
	frontendTarget = picture->attachment ? gfxGlWrapTarget(d, picture->attachment, picture->renderbuffer, picture->width, picture->height, true) : NULL;
	picture->texture = 0;
	if (frontendTarget) {
		glrPictureInto(glr, frontendTarget);
	} else {
		GfxTexture* t = glrPictureTexture(glr);
		picture->texture = t ? gfxGlTexture(t) : 0;
	}
	picture->sync = gfxGlFence(d);
}

static void pictureLater(struct Glr* glr, void* later) {
	glrPictureLater(glr, later != NULL);
}

// Has the picture made where it's shown, straight into the frontend's image or framebuffer.
static void pictureWhereShown(void) {
	gpuGlPost(psx, pictureLater, (void*) 1);
}

enum {
	GL_READ_FRAMEBUFFER = 0x8CA8, GL_DRAW_FRAMEBUFFER = 0x8CA9, GL_FRAMEBUFFER = 0x8D40, GL_COLOR_ATTACHMENT0 = 0x8CE0,
	GL_TEXTURE_2D = 0x0DE1, GL_COLOR_BUFFER_BIT = 0x4000, GL_NEAREST = 0x2600, GL_SYNC_GPU_COMMANDS_COMPLETE = 0x9117,
	GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE = 0x8CD0, GL_FRAMEBUFFER_ATTACHMENT_OBJECT_NAME = 0x8CD1, GL_TEXTURE = 0x1702,
	GL_RENDERBUFFER = 0x8D41,
};

// Binds the frontend's framebuffer and returns its color attachment: a texture or renderbuffer name, or 0
// for the window's own framebuffer (framebuffer 0) or no attachment.
static unsigned frontendAttachment(unsigned framebuffer, bool* renderbuffer) {
	int type = 0, name = 0;
	fgl.BindFramebuffer(GL_FRAMEBUFFER, framebuffer);
	if (framebuffer) fgl.GetFramebufferAttachmentParameteriv(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE, &type);
	if (type != GL_TEXTURE && type != GL_RENDERBUFFER) return 0;
	fgl.GetFramebufferAttachmentParameteriv(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_FRAMEBUFFER_ATTACHMENT_OBJECT_NAME, &name);
	*renderbuffer = type == GL_RENDERBUFFER;
	return (unsigned) name;
}

// Shows the picture from the renderer's thread. Either the thread draws it into the frontend's framebuffer
// and the frontend's commands wait for that on the GPU, or it's copied from the renderer's texture, bottom
// row first.
static void showShared(int w, int h) {
	unsigned const framebuffer = (unsigned) hw.get_current_framebuffer();
	struct SharedPicture picture = { 0 };
	picture.attachment = frontendAttachment(framebuffer, &picture.renderbuffer);
	picture.width = w, picture.height = h;
	picture.wait = fgl.FenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
	fgl.Flush();
	gpuGlRun(psx, pictureShared, &picture);
	if (picture.sync) {
		fgl.WaitSync(picture.sync, 0, UINT64_MAX);
		fgl.DeleteSync(picture.sync);
	}
	if (picture.texture) {
		fgl.BindFramebuffer(GL_READ_FRAMEBUFFER, showFb);
		fgl.FramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, picture.texture, 0);
		fgl.BindFramebuffer(GL_DRAW_FRAMEBUFFER, framebuffer);
		fgl.BlitFramebuffer(0, 0, w, h, 0, h, w, 0, GL_COLOR_BUFFER_BIT, GL_NEAREST);
	}
	fgl.BindFramebuffer(GL_FRAMEBUFFER, framebuffer);
}

// RAM and the scratchpad at their addresses, for achievements (the scratchpad is past RAM in their
// addresses, so it needs the map)
static void giveMemoryMap(void) {
	static struct retro_memory_descriptor descriptors[2];
	descriptors[0] = (struct retro_memory_descriptor) { RETRO_MEMDESC_SYSTEM_RAM, psx->ram, 0, 0x00000000, 0, 0, psx->ramMask + 1, NULL };
	descriptors[1] = (struct retro_memory_descriptor) { RETRO_MEMDESC_SYSTEM_RAM, psx->scratch, 0, 0x1F800000, 0, 0, sizeof psx->scratch, NULL };
	static struct retro_memory_map map = { descriptors, 2 };
	environ_cb(RETRO_ENVIRONMENT_SET_MEMORY_MAPS, &map);
}

// Compiled GPU programs (GL program binaries, Vulkan pipelines) kept in system/arqPSX/cache.
static void shaderCache(void) {
	const char* system = NULL;
	if (!environ_cb(RETRO_ENVIRONMENT_GET_SYSTEM_DIRECTORY, &system) || !system) return;
	char dir[4096];
	snprintf(dir, sizeof dir, "%s/arqPSX", system);
	mkdir(dir, 0755);
	snprintf(dir, sizeof dir, "%s/arqPSX/cache", system);
	mkdir(dir, 0755);
	glesCacheDir(dir);
}

bool retro_load_game(const struct retro_game_info* game) {
	if (!game || !game->path) return false;
	activeBios[0] = 0;
	memset(analogHeld, 0, sizeof analogHeld);
	memset(analogSeen, 0, sizeof analogSeen);
	// The picture in 16 bits unless 24 are asked for: half the bytes for the frontend to take
	const char* colors = optionValue(environ_cb, "arq_psx_colors");
	bool full = colors && !strcmp(colors, "24-bit");
	enum retro_pixel_format format = full ? RETRO_PIXEL_FORMAT_XRGB8888 : RETRO_PIXEL_FORMAT_RGB565;
	if (!environ_cb(RETRO_ENVIRONMENT_SET_PIXEL_FORMAT, &format)) {
		format = RETRO_PIXEL_FORMAT_XRGB8888;
		if (!environ_cb(RETRO_ENVIRONMENT_SET_PIXEL_FORMAT, &format)) return false;
	}
	shaderCache();
	// What Stick Calibration learned, in system/arqPSX/sticks.txt
	const char* system = NULL;
	if (environ_cb(RETRO_ENVIRONMENT_GET_SYSTEM_DIRECTORY, &system) && system) {
		char sticks[4096];
		snprintf(sticks, sizeof sticks, "%s/arqPSX", system);
		mkdir(sticks, 0755);
		snprintf(sticks, sizeof sticks, "%s/arqPSX/sticks.txt", system);
		stickCalibrationLoad(sticks);
	}
	psx = psxCreate();
	gpuOnlyToldOff = false;
	psx->picture565 = format == RETRO_PIXEL_FORMAT_RGB565;
	rotationSet = ~0u;
	const char* mode = optionValue(environ_cb, "arq_psx_mode");
	if (mode) psx->mode = psxMode(mode);
	if (!strcmp(optionValue(environ_cb, "arq_psx_cpu") ? optionValue(environ_cb, "arq_psx_cpu") : "", "Interpreter")) jitFree(psx);
	psx->cdReadSpeed = cdSpeed("arq_psx_cd_read", false);
	psx->cdSeekSpeed = cdSpeed("arq_psx_cd_seek", true);
	if (optionValue(environ_cb, "arq_psx_draw_threads")) psx->gpuWorkers = !strcmp(optionValue(environ_cb, "arq_psx_draw_threads"), "2") ? 2 : !strcmp(optionValue(environ_cb, "arq_psx_draw_threads"), "Auto") ? 0 : 1;
	liveOptions();
	snprintf(gamePath, sizeof gamePath, "%s", game->path);
	if (archiveIs(game->path) && !openArchive(game->path)) return false;
	if (hasExtension(game->path, ".exe")) {
		FILE* f = fopen(game->path, "rb");
		if (!f) return false;
		fseek(f, 0, SEEK_END);
		psx->exeSize = ftell(f);
		fseek(f, 0, SEEK_SET);
		psx->exe = malloc(psx->exeSize);
		if (fread(psx->exe, 1, psx->exeSize, f) != psx->exeSize) {
			fclose(f);
			return false;
		}
		fclose(f);
		discs = 0;
	} else {
		discs = discCount(gamePath);
		discIndex = 0;
		psx->disc = discOpenIndex(gamePath, 0);
		if (!psx->disc) {
			log_cb(RETRO_LOG_ERROR, "arqPSX: can't read %s\n", gamePath);
			return false;
		}
		preload();
		psx->region = discRegion(psx->disc);
	}
	const char* region = optionValue(environ_cb, "arq_psx_region");
	if (region && strcmp(region, "Auto")) psx->region = !strcmp(region, "PAL") ? 'E' : !strcmp(region, "NTSC-J") ? 'I' : 'A';
	psx->pal = psx->region == 'E';
	psx->gpu.progressive = isOn("arq_psx_progressive");
	if (psx->pal && isOn("arq_psx_ntsc")) {
		psx->pal = false;
		psx->gpu.forceNtsc = true;
	}
	loadBios(psx->region);
	sioFormatCard(&psx->sio.card[0]);
	openCard(0, game->path);
	openCard(1, game->path);
	const char* tap = optionValue(environ_cb, "arq_psx_multitap");
	psx->sio.tap[0].on = tap && (!strcmp(tap, "Port 1") || !strcmp(tap, "Both"));
	psx->sio.tap[1].on = tap && (!strcmp(tap, "Port 2") || !strcmp(tap, "Both"));
	for (int i = 0; i < 8; i++) {
		struct Pad* d = sioPlayer(psx, i);
		if (!d) continue;
		setKind(d, padKind[i]);
		d->analogMode = analogStart();
		memset(d->axes, 128, sizeof d->axes);
	}
	const char* ram = optionValue(environ_cb, "arq_psx_ram");
	psxRam8(psx, ram && !strcmp(ram, "8 MB"));
	// The software renderer upscaled (to 4x), with one drawing thread
	const char* drawing = optionValue(environ_cb, "arq_psx_renderer");
	if (!drawing || !strcmp(drawing, "Software")) {
		int scale = scaleOption();
		psx->softScale = scale < 1 ? 1 : scale > 4 ? 4 : scale;
		if (psx->softScale > 1) psx->gpuWorkers = 1;
	}
	psxReset(psx);
	giveMemoryMap();
	psx->fastBoot = psx->disc && isOn("arq_psx_fast_boot");
	if (!environ_cb(RETRO_ENVIRONMENT_GET_RUMBLE_INTERFACE, &rumble)) rumble.set_rumble_state = NULL;
	const char* renderer = optionValue(environ_cb, "arq_psx_renderer");
	hw.context_type = RETRO_HW_CONTEXT_NONE;
	if (renderer && !strcmp(renderer, "OpenGL") && !askContext()) {
		log_cb(RETRO_LOG_WARN, "arqPSX: the frontend has no OpenGL context for the core; the software renderer draws\n");
	}
	if (renderer && !strcmp(renderer, "Vulkan") && !askVulkan()) {
		log_cb(RETRO_LOG_WARN, "arqPSX: the frontend has no Vulkan context for the core; the software renderer draws\n");
	}
	showOptions();
	return true;
}

bool retro_load_game_special(unsigned type, const struct retro_game_info* info, size_t num) {
	return false;
}

void retro_unload_game(void) {
	if (!psx) return;
	stickCalibrationSave(true);
	for (int n = 0; n < 2; n++) {
		if (cardPath[n][0] && (cardWait[n] || psx->sio.card[n].dirty)) saveCard(n);
	}
	// The frontend can destroy its hardware context after unloading the game, when
	// psx is already NULL. Stop and join the renderer while its owner still exists.
	gpuGlStop(psx);
	discClose(psx->disc);
	free(psx->exe);
	jitFree(psx);
	// Let the GPU renderer go while the frontend's context or device still exists. context_destroy, which
	// also stops it, may come after this, when there's no game left to stop it for.
	gpuGlStop(psx);
	gpuFree(psx);
	spuFree(psx);
	psxDestroy(psx);
	psx = NULL;
	activeBios[0] = 0;
	archiveClose(archive);
	archive = NULL;
}

unsigned retro_get_region(void) {
	return psx && psx->pal ? RETRO_REGION_PAL : RETRO_REGION_NTSC;
}

// Control Swap's hotkey (as arqN64's): player 1's Start or Select held, the D-pad (or L3) switches it.
// Start goes to the game as a short press when let go before START_LONG frames without the switch, or
// as held after them; the D-pad (or L3) doesn't while Start or Select is held.
enum { START_LONG = 20, START_PULSE = 2 };
static bool startCombo, selectHeld, startUsed, hotkeyL3;
static int startFrames, startPulse, swapLocal = -1;

static bool controlSwap(void) {
	if (swapLocal >= 0) return swapLocal;
	const char* swap = optionValue(environ_cb, "arq_psx_control_swap");
	return swap && !strcmp(swap, "D-Pad / Left Stick");
}

static void controlHotkeys(void) {
	const char* hotkeys = optionValue(environ_cb, "arq_psx_swap_hotkeys");
	if (!hotkeys) hotkeys = "Start + D-Pad";
	startCombo = !strncmp(hotkeys, "Start", 5);
	hotkeyL3 = strstr(hotkeys, "L3") != NULL;
	bool start = startCombo && input_state_cb(0, RETRO_DEVICE_JOYPAD, 0, RETRO_DEVICE_ID_JOYPAD_START);
	selectHeld = !strncmp(hotkeys, "Select", 6) && input_state_cb(0, RETRO_DEVICE_JOYPAD, 0, RETRO_DEVICE_ID_JOYPAD_SELECT);
	startPulse -= startPulse > 0;
	if (start) {
		startFrames++;
	} else {
		if (startFrames && startFrames <= START_LONG && !startUsed) startPulse = START_PULSE;
		startFrames = 0;
		startUsed = false;
	}
	bool trigger = false;
	if (hotkeyL3) trigger = input_state_cb(0, RETRO_DEVICE_JOYPAD, 0, RETRO_DEVICE_ID_JOYPAD_L3) != 0;
	for (unsigned id = RETRO_DEVICE_ID_JOYPAD_UP; !hotkeyL3 && id <= RETRO_DEVICE_ID_JOYPAD_RIGHT; id++) trigger |= input_state_cb(0, RETRO_DEVICE_JOYPAD, 0, id) != 0;
	bool down = (start || selectHeld) && trigger;
	static bool held;
	if (down && !held) {
		bool now = !controlSwap();
		struct retro_variable set = { "arq_psx_control_swap", now ? "D-Pad / Left Stick" : "Off" };
		swapLocal = environ_cb(RETRO_ENVIRONMENT_SET_VARIABLE, &set) ? -1 : now;
		showMessage(now ? "Control Swap: D-Pad / Left Stick" : "Control Swap: Off", 120);
	}
	held = down;
	startUsed |= down && start;
}

// A button as the game sees it: player 1's Start, and the D-pad (or L3), held back while the hotkey's held.
static bool pressed(unsigned port, unsigned id) {
	bool trigger = hotkeyL3 ? id == RETRO_DEVICE_ID_JOYPAD_L3 : id >= RETRO_DEVICE_ID_JOYPAD_UP && id <= RETRO_DEVICE_ID_JOYPAD_RIGHT;
	if (port == 0 && selectHeld && trigger) return false;
	if (port == 0 && startCombo) {
		if (id == RETRO_DEVICE_ID_JOYPAD_START) return startPulse > 0 || (startFrames > START_LONG && !startUsed);
		if (startFrames && trigger) return false;
	}
	return input_state_cb(port, RETRO_DEVICE_JOYPAD, 0, id) != 0;
}

static uint16_t readPad(unsigned port) {
	static const unsigned ids[16] = {
		RETRO_DEVICE_ID_JOYPAD_SELECT, RETRO_DEVICE_ID_JOYPAD_L3, RETRO_DEVICE_ID_JOYPAD_R3, RETRO_DEVICE_ID_JOYPAD_START,
		RETRO_DEVICE_ID_JOYPAD_UP, RETRO_DEVICE_ID_JOYPAD_RIGHT, RETRO_DEVICE_ID_JOYPAD_DOWN, RETRO_DEVICE_ID_JOYPAD_LEFT,
		RETRO_DEVICE_ID_JOYPAD_L2, RETRO_DEVICE_ID_JOYPAD_R2, RETRO_DEVICE_ID_JOYPAD_L, RETRO_DEVICE_ID_JOYPAD_R,
		RETRO_DEVICE_ID_JOYPAD_X, RETRO_DEVICE_ID_JOYPAD_A, RETRO_DEVICE_ID_JOYPAD_B, RETRO_DEVICE_ID_JOYPAD_Y,
	};
	uint16_t buttons = 0;
	for (int i = 0; i < 16; i++) {
		if (pressed(port, ids[i])) buttons |= 1 << i;
	}
	const struct Pad* d = sioPlayer(psx, (int) port);
	if (controlSwap() && ((d->dualShock && d->analogMode) || d->dualAnalog)) {
		// (the left stick as the D-pad, pushed past halfway; the D-pad is the stick, readSticks. Only
		// while the pad's analog: a digital one keeps its D-pad)
		int x = input_state_cb(port, RETRO_DEVICE_ANALOG, RETRO_DEVICE_INDEX_ANALOG_LEFT, RETRO_DEVICE_ID_ANALOG_X);
		int y = input_state_cb(port, RETRO_DEVICE_ANALOG, RETRO_DEVICE_INDEX_ANALOG_LEFT, RETRO_DEVICE_ID_ANALOG_Y);
		buttons = (buttons & ~0xF0) | (y < -16384 ? 1 << 4 : 0) | (x > 16384 ? 1 << 5 : 0) | (y > 16384 ? 1 << 6 : 0) | (x < -16384 ? 1 << 7 : 0);
	}
	const char* dpad = optionValue(environ_cb, "arq_psx_analog_dpad");
	if (dpad && !strcmp(dpad, "On") && !(d->dualShock && d->analogMode) && !d->dualAnalog) {
		int x = input_state_cb(port, RETRO_DEVICE_ANALOG, RETRO_DEVICE_INDEX_ANALOG_LEFT, RETRO_DEVICE_ID_ANALOG_X);
		int y = input_state_cb(port, RETRO_DEVICE_ANALOG, RETRO_DEVICE_INDEX_ANALOG_LEFT, RETRO_DEVICE_ID_ANALOG_Y);
		if (y < -16384) buttons |= 1 << 4;
		if (x > 16384) buttons |= 1 << 5;
		if (y > 16384) buttons |= 1 << 6;
		if (x < -16384) buttons |= 1 << 7;
	}
	return buttons;
}

// A stick's axis from the frontend (-32768 to 32767) as the DualShock gives it (0-255): within the
// deadzone centred, beyond it scaled to the full travel and by the sensitivity.
static uint8_t axisByte(int32_t v) {
	const char* dz = optionValue(environ_cb, "arq_psx_deadzone");
	const char* sens = optionValue(environ_cb, "arq_psx_sensitivity");
	int32_t dead = dz ? atoi(dz) * 32767 / 100 : 0, scale = sens ? atoi(sens) : 100;
	if (dead || scale != 100) {
		int32_t m = v < 0 ? -v : v;
		m = m <= dead ? 0 : (int32_t) ((int64_t) (m - dead) * 32767 / (32767 - dead) * scale / 100);
		if (m > 32767) m = 32767;
		v = v < 0 ? -m : m;
	}
	return (uint8_t) (((v + 32768) * 255 + 32767) / 65535);
}

static uint8_t padAxis(unsigned port, unsigned stick, unsigned axis) {
	return axisByte(input_state_cb(port, RETRO_DEVICE_ANALOG, stick, axis));
}

// A DualShock's or Dual Analog's sticks, evened out by Stick Calibration when it's on.
static void readSticks(unsigned port, struct Pad* d) {
	bool const calibrate = isOn("arq_psx_stick_calibration");
	for (int n = 0; n < 2; n++) {
		unsigned const stick = n ? RETRO_DEVICE_INDEX_ANALOG_LEFT : RETRO_DEVICE_INDEX_ANALOG_RIGHT;
		int x = input_state_cb(port, RETRO_DEVICE_ANALOG, stick, RETRO_DEVICE_ID_ANALOG_X);
		int y = input_state_cb(port, RETRO_DEVICE_ANALOG, stick, RETRO_DEVICE_ID_ANALOG_Y);
		if (n && controlSwap() && ((d->dualShock && d->analogMode) || d->dualAnalog)) {
			// (Control Swap: the D-pad as the left stick pushed all the way)
			x = (pressed(port, RETRO_DEVICE_ID_JOYPAD_RIGHT) - pressed(port, RETRO_DEVICE_ID_JOYPAD_LEFT)) * 32767;
			y = (pressed(port, RETRO_DEVICE_ID_JOYPAD_DOWN) - pressed(port, RETRO_DEVICE_ID_JOYPAD_UP)) * 32767;
		} else if (calibrate) {
			stickCalibrate(port, stick, &x, &y);
		}
		d->axes[n][0] = axisByte(x);
		d->axes[n][1] = axisByte(y);
	}
}

// A DualShock's Analog button: L3 and R3 together, immediately or after the chosen hold.
static void readDualShock(unsigned port, struct Pad* d) {
	readSticks(port, d);
	const char* combo = optionValue(environ_cb, "arq_psx_analog_combo");
	bool on = !combo || strcmp(combo, "Off");
	unsigned delay = combo && !strcmp(combo, "Hold 1 second") ? (psx->pal ? 50 : 60) : 1;
	if (on && (d->buttons & 6) == 6) {
		if (analogHeld[port] < 60) analogHeld[port]++;
	} else analogHeld[port] = 0;
	bool was = d->analogButton;
	d->analogButton = analogHeld[port] >= delay;
	if (d->analogButton && !was && d->analogLocked) {
		char text[96];
		snprintf(text, sizeof text, "Port %u: DualShock locked in %s mode by game", port + 1, d->analogMode ? "Analog" : "Digital");
		showMessage(text, 180);
	}
	sioPadInput(d);
}

static void readMouse(unsigned port, struct Pad* d) {
	int dx = input_state_cb(port, RETRO_DEVICE_MOUSE, 0, RETRO_DEVICE_ID_MOUSE_X);
	int dy = input_state_cb(port, RETRO_DEVICE_MOUSE, 0, RETRO_DEVICE_ID_MOUSE_Y);
	uint8_t buttons = (input_state_cb(port, RETRO_DEVICE_MOUSE, 0, RETRO_DEVICE_ID_MOUSE_RIGHT) ? 1 : 0) |
	                  (input_state_cb(port, RETRO_DEVICE_MOUSE, 0, RETRO_DEVICE_ID_MOUSE_LEFT) ? 2 : 0);
	sioMouseInput(d, dx, dy, buttons);
	sioPadInput(d);
}

// An analog button: the trigger's travel when the frontend has it, else all or nothing.
static uint8_t analogButton(unsigned port, unsigned trigger, unsigned button) {
	int v = input_state_cb(port, RETRO_DEVICE_ANALOG, RETRO_DEVICE_INDEX_ANALOG_BUTTON, trigger);
	if (input_state_cb(port, RETRO_DEVICE_JOYPAD, 0, button) || input_state_cb(port, RETRO_DEVICE_JOYPAD, 0, trigger)) v = 32767;
	return (uint8_t) (v * 255 / 32767);
}

// A NeGcon on a RetroPad: the left stick twists it, Cross (or R2) is I, Square (or L2) II, L1 its L;
// Circle A, Triangle B, R1 its R.
static void readNegcon(unsigned port, struct Pad* d) {
	d->buttons &= 0x38F8;
	d->twist = padAxis(port, RETRO_DEVICE_INDEX_ANALOG_LEFT, RETRO_DEVICE_ID_ANALOG_X);
	d->analog[0] = analogButton(port, RETRO_DEVICE_ID_JOYPAD_R2, RETRO_DEVICE_ID_JOYPAD_B);
	d->analog[1] = analogButton(port, RETRO_DEVICE_ID_JOYPAD_L2, RETRO_DEVICE_ID_JOYPAD_Y);
	d->analog[2] = input_state_cb(port, RETRO_DEVICE_JOYPAD, 0, RETRO_DEVICE_ID_JOYPAD_L) ? 255 : 0;
}

// A Densha de Go! two-handle controller (SLPH-00051) on a RetroPad: Right and Left move the power handle
// a notch, Down and Up the brake, L2 puts it on emergency; Y is its A, B its B, A its C. Each notch is a
// set of buttons pressed, and Up and Down always are (the Train Controller Database's tables).
static uint16_t readTrain(unsigned port, uint16_t in) {
	static const uint16_t power[6] = { 0x00A0, 0x1020, 0x0020, 0x1080, 0x0080, 0x1000 };
	static const uint16_t brake[10] = { 0x0B00, 0x0E00, 0x0A00, 0x0700, 0x0300, 0x0600, 0x0200, 0x0D00, 0x0900, 0x0000 };
	uint16_t pressed = in & ~trainWas[port];
	trainWas[port] = in;
	int* p = &powerNotch[port];
	int* b = &brakeNotch[port];
	if ((pressed & 0x0020) && *p < 5) (*p)++;
	if ((pressed & 0x0080) && *p > 0) (*p)--;
	if ((pressed & 0x0040) && *b < 9) (*b)++;
	if ((pressed & 0x0010) && *b > 0) (*b)--;
	if (pressed & 0x0100) *b = 9;
	return (uint16_t) ((in & 0xE009) | 0x0050 | power[*p] | brake[*b]);
}

// A GunCon from the frontend's light gun: trigger, A (aux A), B (aux B), and its reload as the
// off-screen shot.
// Where each player's gun points (0-1 across and down; below 0 when off the screen), for its crosshair
static float aimX[8], aimY[8] = { -1, -1, -1, -1, -1, -1, -1, -1 };
static const uint32_t aimColors[8] = { 0xFF2020, 0x2060FF, 0x20E020, 0xFFE020, 0xFF20FF, 0x20FFFF, 0xFF8020, 0xFFFFFF };

static void readGun(unsigned port, struct Pad* d) {
	int x = input_state_cb(port, RETRO_DEVICE_LIGHTGUN, 0, RETRO_DEVICE_ID_LIGHTGUN_SCREEN_X);
	int y = input_state_cb(port, RETRO_DEVICE_LIGHTGUN, 0, RETRO_DEVICE_ID_LIGHTGUN_SCREEN_Y);
	bool offscreen = input_state_cb(port, RETRO_DEVICE_LIGHTGUN, 0, RETRO_DEVICE_ID_LIGHTGUN_IS_OFFSCREEN);
	aimX[port] = (float) (x + 32767) / 65534.0f;
	aimY[port] = offscreen ? -1.0f : (float) (y + 32767) / 65534.0f;
	const char* scale = optionValue(environ_cb, "arq_psx_guncon_scale");
	if (scale && atoi(scale) != 100) {
		int64_t v = (int64_t) x * atoi(scale) / 100;
		x = (int) (v < -32767 ? -32767 : v > 32767 ? 32767 : v);
	}
	const char* scaleY = optionValue(environ_cb, "arq_psx_guncon_scale_y");
	if (scaleY && atoi(scaleY) != 100) {
		int64_t v = (int64_t) y * atoi(scaleY) / 100;
		y = (int) (v < -32767 ? -32767 : v > 32767 ? 32767 : v);
	}
	uint8_t buttons = (input_state_cb(port, RETRO_DEVICE_LIGHTGUN, 0, RETRO_DEVICE_ID_LIGHTGUN_TRIGGER) ? 1 : 0) |
	                  (input_state_cb(port, RETRO_DEVICE_LIGHTGUN, 0, RETRO_DEVICE_ID_LIGHTGUN_AUX_A) ? 2 : 0) |
	                  (input_state_cb(port, RETRO_DEVICE_LIGHTGUN, 0, RETRO_DEVICE_ID_LIGHTGUN_AUX_B) ? 4 : 0) |
	                  (input_state_cb(port, RETRO_DEVICE_LIGHTGUN, 0, RETRO_DEVICE_ID_LIGHTGUN_RELOAD) ? 8 : 0);
	if (d->justifier) {
		// Its trigger, its other button (aux A), Start, and the reload's off-screen shot
		uint8_t j = (buttons & 1) | (buttons & 2) | (input_state_cb(port, RETRO_DEVICE_LIGHTGUN, 0, RETRO_DEVICE_ID_LIGHTGUN_START) ? 4 : 0) | (buttons & 8);
		sioJustifierInput(psx, d, x, y, offscreen, j);
		return;
	}
	sioGunInput(psx, d, x, y, offscreen, buttons);
}

// The guns' crosshairs, on the GL renderer's picture or into the software one's (drawn anew each frame).
static void glCrosshairs(struct Glr* glr, void* unused) {
	for (int i = 0; i < 8; i++) {
		const struct Pad* d = sioPlayer(psx, i);
		if (d && (d->gun || d->justifier) && aimY[i] >= 0) glrCrosshair(glr, aimX[i], aimY[i], aimColors[i]);
	}
}

static void softCrosshairs(uint8_t* frame, int w, int h, int pitch) {
	for (int i = 0; i < 8; i++) {
		const struct Pad* d = sioPlayer(psx, i);
		if (!d || !(d->gun || d->justifier) || aimY[i] < 0) continue;
		int cx = (int) (aimX[i] * (float) w), cy = (int) (aimY[i] * (float) h), arm = h / 40 + 2;
		uint32_t c = aimColors[i];
		uint16_t c565 = (uint16_t) ((c >> 8 & 0xF800) | (c >> 5 & 0x07E0) | (c >> 3 & 0x1F));
		for (int k = -arm; k <= arm; k++) {
			int pts[2][2] = { { cx + k, cy }, { cx, cy + k } };
			for (int j = 0; j < 2; j++) {
				int x = pts[j][0], y = pts[j][1];
				if (x < 0 || y < 0 || x >= w || y >= h) continue;
				if (psx->picture565) ((uint16_t*) (frame + (size_t) y * pitch))[x] = c565;
				else ((uint32_t*) (frame + (size_t) y * pitch))[x] = c;
			}
		}
	}
}

// The DualShocks' motors to the frontend's rumble, when they change.
static void padRumble(void) {
	static uint8_t was[8][2];
	if (!rumble.set_rumble_state) return;
	for (unsigned port = 0; port < 8; port++) {
		const struct Pad* d = sioPlayer(psx, (int) port);
		if (!d) break;
		uint8_t large, small;
		sioPadRumble(d, &large, &small);
		// The bias: the large motor's weakest speed (a real one barely turns at low values)
		const char* bias = optionValue(environ_cb, "arq_psx_rumble_bias");
		int b = bias ? atoi(bias) * 255 / 100 : 0;
		if (large) large = (uint8_t) (b + large * (255 - b) / 255);
		if (large != was[port][0]) rumble.set_rumble_state(port, RETRO_RUMBLE_STRONG, (uint16_t) (large * 257));
		if (small != was[port][1]) rumble.set_rumble_state(port, RETRO_RUMBLE_WEAK, (uint16_t) (small * 257));
		was[port][0] = large;
		was[port][1] = small;
	}
}

void retro_run(void) {
	input_poll_cb();
	controlHotkeys();
	for (unsigned port = 0; port < 8; port++) {
		struct Pad* d = sioPlayer(psx, (int) port);
		if (!d) break;
		d->buttons = readPad(port);
		// (a Pop'n controller's Left, Down and Right always read pressed)
		if (padKind[port] == PAD_POPN) d->buttons |= 0x00E0;
		if (padKind[port] == PAD_TRAIN) d->buttons = readTrain(port, d->buttons);
		if (d->dualShock) readDualShock(port, d);
		if (d->dualAnalog) readSticks(port, d);
		if (d->mouse) readMouse(port, d);
		if (d->negcon) readNegcon(port, d);
		// (a Jogcon's wheel turned as far as the left stick is, a full turn of the stick 128 steps either way)
		if (d->jogcon) d->jogPos = (int16_t) (padAxis(port, RETRO_DEVICE_INDEX_ANALOG_LEFT, RETRO_DEVICE_ID_ANALOG_X) - 128);
		if (d->gun || d->justifier) readGun(port, d);
	}
	stickCalibrationSave(false);
	bool updated = false;
	if (environ_cb(RETRO_ENVIRONMENT_GET_VARIABLE_UPDATE, &updated) && updated) liveOptions();
	// Frames the frontend won't show or play (run-ahead's): no picture made, no sound given
	int enabled = 3;
	if (!environ_cb(RETRO_ENVIRONMENT_GET_AUDIO_VIDEO_ENABLE, &enabled)) enabled = 3;
	psx->pictureOff = !(enabled & 1);
	psx->skipAdvice = soundActive && (soundShort || soundFull <= 33);
	// If the renderer is in the frontend's own GL context, the frontend has drawn in it since the last frame
	if (psx->gpuGl && !shared && hw.context_type != RETRO_HW_CONTEXT_NONE && hw.context_type != RETRO_HW_CONTEXT_VULKAN) gpuGlRun(psx, glForget, NULL);
	psxRunFrame(psx);
	if (psx->gpuOnlyGaveUp && !gpuOnlyToldOff) {
		log_cb(RETRO_LOG_INFO, "arqPSX: Draw on the GPU Only (Auto) is off for this game: reading VRAM back from the GPU took over 1 ms a frame\n");
		gpuOnlyToldOff = true;
	}
	for (unsigned port = 0; port < 8; port++) {
		const struct Pad* d = sioPlayer(psx, (int) port);
		if (!d) break;
		if (d->dualShock && (!analogSeen[port] || analogWas[port] != d->analogMode)) padModeMessage(port, d);
	}
	static bool libcryptShown;
	if (psx->libcryptMissing && !libcryptShown) {
		struct retro_message message = { "LibCrypt disc: put its .sbi file next to the image, or the game fails its copy check", 600 };
		environ_cb(RETRO_ENVIRONMENT_SET_MESSAGE, &message);
		log_cb(RETRO_LOG_WARN, "arqPSX: %s\n", message.msg);
		libcryptShown = true;
	}
	cardFrame();
	padRumble();
	if (psx->gpuGl) {
		if (scaleOption() > sizedScale) {
			// A larger framebuffer first: the frontend makes the context again, the renderer starting at
			// the new scale
			struct retro_system_av_info info;
			retro_get_system_av_info(&info);
			environ_cb(RETRO_ENVIRONMENT_SET_SYSTEM_AV_INFO, &info);
		} else if (psx->gpuGl && scaleOption() != glScale) {
			// The renderer again at the new scale, on the same context
			gpuGlStop(psx);
			char error[256] = "";
			glScale = scaleOption();
			if (!gpuGlStart(psx, &host, glScale, shared || hw.context_type == RETRO_HW_CONTEXT_VULKAN, error, sizeof error)) {
				log_cb(RETRO_LOG_ERROR, "arqPSX: renderer: %s\n", error);
			}
			glOptions();
		} else if (hw.context_type != RETRO_HW_CONTEXT_VULKAN && glThreadOption() != glThreaded) {
			// Restart the renderer on a thread of its own or in the frontend's context, as the option now says
			glStop();
			glStart();
		}
	}
	// A buffer frame skip left out stays unshown (for at most 9 frames, should the game not flip again)
	static int unshown;
	unshown = psx->frameSkip && !psx->shownDrawn && unshown < 9 ? unshown + 1 : 0;
	if (unshown && !psx->pictureOff) {
		video_cb(NULL, lastW, lastH, 0);
		psx->pictureOff = true;
	}
	if (psx->pictureOff) {
		int n = spuSamples(audio);
		if (n > 0 && (enabled & 2)) audio_batch_cb(audio, n);
		return;
	}
	struct Glr* glr = gpuGlFrame(psx);
	if (glr) {
		int w, h;
		glrPictureSize(glr, &w, &h);
		float ratio = aspect(w, h);
		if (w != lastW || h != lastH || ratio != lastAspect) {
			struct retro_game_geometry g = { w, h, 768 * sizedScale, 576 * sizedScale, ratio };
			lastAspect = ratio;
			environ_cb(RETRO_ENVIRONMENT_SET_GEOMETRY, &g);
			lastW = w;
			lastH = h;
		}
		if (isOn("arq_psx_crosshair")) gpuGlRun(psx, glCrosshairs, NULL);
		pictureGiven = true;
		if (shared) showShared(w, h);
		else gpuGlRun(psx, show, &hw);
		video_cb(pictureGiven ? RETRO_HW_FRAME_BUFFER_VALID : NULL, w, h, 0);
		int n = spuSamples(audio);
		if (n > 0) audio_batch_cb(audio, n);
		return;
	}
	int w, h, pitch;
	const uint8_t* frame = gpuPicture(psx, &w, &h, &pitch);
	// The picture as last time: the frontend shows that one again
	bool changed = gpuPictureChanged(psx);
	if (isOn("arq_psx_crosshair")) {
		softCrosshairs((uint8_t*) frame, w, h, pitch);
		gpuPictureForget(psx);
		changed = true;
	}
	// (upscaled, all of it scale times as many pixels)
	int scale = gpuPictureScale(psx);
	const char* crop = optionValue(environ_cb, "arq_psx_crop");
	if (crop && !strcmp(crop, "Borders")) {
		int x, y;
		gpuDisplayArea(psx, &x, &y, &w, &h);
		x *= scale, y *= scale, w *= scale, h *= scale;
		frame += (size_t) y * pitch + (size_t) x * (psx->picture565 ? 2 : 4);
	} else if (!crop || !strcmp(crop, "Overscan") || !strcmp(crop, "On")) {
		// To the display mode's width, and the lines games mostly use (224 or 256, twice that for 480i)
		static const int widths[4] = { 256, 320, 512, 640 };
		int width = ((psx->gpu.displayMode & 0x40) ? 368 : widths[psx->gpu.displayMode & 3]) * scale;
		int interlace = h > 288 * scale, y = ((psx->pal ? 16 : 8) << interlace) * scale;
		int x = w > width ? (w - width) / 2 : 0;
		frame += (size_t) y * pitch + (size_t) x * (psx->picture565 ? 2 : 4);
		w -= x * 2;
		h -= y * 2;
	}
	int interlace = h > 288 * scale, top = (psx->cropLines[0] << interlace) * scale, cut = top + ((psx->cropLines[1] << interlace) * scale);
	int across = (psx->cropDots[0] + psx->cropDots[1]) * scale;
	if (cut < h && across < w) {
		frame += (size_t) top * pitch + (size_t) (psx->cropDots[0] * scale) * (psx->picture565 ? 2 : 4);
		h -= cut;
		w -= across;
	}
	if (!psx->picture565 && (psx->gpu.displayMode & 0x10) && isOn("arq_psx_chroma")) frame = smoothChroma(frame, w, h, &pitch);
	float ratio = aspect(w, h);
	if (w != lastW || h != lastH || ratio != lastAspect) {
		lastAspect = ratio;
		struct retro_game_geometry g = { w, h, 768 * scale, 576 * scale, ratio };
		environ_cb(RETRO_ENVIRONMENT_SET_GEOMETRY, &g);
		lastW = w;
		lastH = h;
		changed = true;
	}
	static const uint8_t* lastFrame;
	if (frame != lastFrame) changed = true;
	lastFrame = frame;
	static int canDupe = -1;
	if (canDupe < 0) {
		bool can = false;
		canDupe = environ_cb(RETRO_ENVIRONMENT_GET_CAN_DUPE, &can) && can;
	}
	video_cb(changed || !canDupe ? frame : NULL, w, h, (size_t) pitch);
	int n = spuSamples(audio);
	if (n > 0) audio_batch_cb(audio, n);
}

void retro_reset(void) {
	psxReset(psx);
	psx->fastBoot = psx->disc && isOn("arq_psx_fast_boot");
}

size_t retro_serialize_size(void) {
	return psx ? psxStateSize(psx) : 0;
}

static void noteNetplay(void) {
	enum retro_savestate_context context = RETRO_SAVESTATE_CONTEXT_NORMAL;
	if (!netplaySeen && environ_cb(RETRO_ENVIRONMENT_GET_SAVESTATE_CONTEXT, &context) && context == RETRO_SAVESTATE_CONTEXT_ROLLBACK_NETPLAY) {
		netplaySeen = true;
		frameSkip();
	}
}

bool retro_serialize(void* data, size_t size) {
	noteNetplay();
	return psx && psxSaveState(psx, data, size);
}

bool retro_unserialize(const void* data, size_t size) {
	noteNetplay();
	if (!psx || !psxLoadState(psx, data, size)) return false;
	for (int n = 0; n < 2; n++) {
		if (cardPath[n][0]) cardWait[n] = 60;
	}
	return true;
}
void retro_cheat_reset(void) {
	cheatReset();
}

void retro_cheat_set(unsigned index, bool enabled, const char* code) {
	if (!cheatSet(index, enabled, code)) log_cb(RETRO_LOG_WARN, "arqPSX: cheat %u (%s) isn't a GameShark code it can read\n", index, code);
}

void* retro_get_memory_data(unsigned id) {
	if (!psx) return NULL;
	switch (id) {
	case RETRO_MEMORY_SAVE_RAM: return cardPath[0][0] || !psx->sio.card[0].present ? NULL : psx->sio.card[0].data;
	case RETRO_MEMORY_SYSTEM_RAM: return psx->ram;
	}
	return NULL;
}

size_t retro_get_memory_size(unsigned id) {
	switch (id) {
	case RETRO_MEMORY_SAVE_RAM: return psx && (cardPath[0][0] || !psx->sio.card[0].present) ? 0 : sizeof psx->sio.card[0].data;
	case RETRO_MEMORY_SYSTEM_RAM: return psx->ramMask + 1;
	}
	return 0;
}
