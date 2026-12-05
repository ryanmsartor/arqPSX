cmake_minimum_required(VERSION 3.13)
project(arqPSX C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_EXTENSIONS ON)
if(NOT CMAKE_BUILD_TYPE)
	set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
add_compile_options(-Wall -Wextra -Wno-unused-parameter)

set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)

# Arqulators, from the arqulators submodule (git submodule update --init): the discs and archives
# (disc.h, archive.h) with libchdr, the code generators, libretro's pieces, gfx and the app
if(NOT EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/arqulators/CMakeLists.txt)
	message(FATAL_ERROR "arqPSX builds with the arqulators submodule: git submodule update --init")
endif()
# (lrshot, which runs any libretro core headless, beside psxrun)
set(ARQULATORS_TOOLS ON)
add_subdirectory(arqulators)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|aarch64|arm64|arm.*)$")
	set(JIT_SOURCE src/jit.c)
else()
	set(JIT_SOURCE src/jit_none.c)
endif()
# arq_psx, the standalone app: Arqulators' (arqulators/app) with the core linked in, named by app.cmake
option(ARQ_PSX_APP "Build arq_psx, the standalone SDL2 app" OFF)
option(ARQPSX_DIAGNOSTICS "Enable Vulkan/GL renderer trace and frame captures" OFF)
option(ARQPSX_DIAGNOSTIC_PASS_BREAKS "End the Vulkan VRAM render pass after each draw batch (diagnostic A/B)" OFF)

add_library(arq_psx STATIC
	src/bios-image.c
	src/bus.c
	src/cdrom.c
	src/cheat.c
	src/cpu.c
	src/dma.c
	src/gles.c
	src/glr.c
	src/gpu.c
	src/gte.c
	src/mdec.c
	src/pgxp/pgxp_cpu.c
	src/pgxp/pgxp_gpu.c
	src/pgxp/pgxp_gte.c
	src/pgxp/pgxp_main.c
	src/pgxp/pgxp_mem.c
	src/pgxp/pgxp_value.c
	${JIT_SOURCE}
	src/psx.c
	src/sio.c
	src/texrep.c
	src/spu.c
	src/timers.c
)
target_include_directories(arq_psx PUBLIC src)
# PGXP (Beetle PSX's pgxp/) logs through libretro's log interface; texture replacement writes PNGs with
# libchdr's miniz
target_include_directories(arq_psx PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/arqulators/deps/libchdr/deps/miniz-3.1.1)
find_package(Threads REQUIRED)
target_link_libraries(arq_psx PUBLIC arqulators-disc arqulators-emit arqulators-libretro miniz m Threads::Threads ${CMAKE_DL_LIBS})
target_compile_options(arq_psx PRIVATE -O2)
if(ARQPSX_DIAGNOSTICS)
	set_source_files_properties(src/glr.c libretro/libretro.c PROPERTIES COMPILE_DEFINITIONS ARQPSX_DIAGNOSTICS)
	if(ARQPSX_DIAGNOSTIC_PASS_BREAKS)
		set_source_files_properties(src/glr.c APPEND PROPERTY COMPILE_DEFINITIONS ARQPSX_DIAGNOSTIC_PASS_BREAKS)
	endif()
endif()
# Hidden: inside the libretro core its functions call each other directly, not through the PLT
set_target_properties(arq_psx PROPERTIES C_VISIBILITY_PRESET hidden)
# GCC's -O2 cost model won't vectorize the scanline output's 16- to 32-bit widening
set_source_files_properties(src/gpu.c src/cdrom.c PROPERTIES COMPILE_OPTIONS $<$<C_COMPILER_ID:GNU>:-fvect-cost-model=dynamic>)

# The GPU renderer (src/glr.c) draws with Arqulators' gfx on Vulkan or GL (arqulators/cmake/gfx.cmake). Its
# shaders are compiled to SPIR-V, and to GLSL for GL, during the build. gfx needs C++ for AMD's Vulkan Memory
# Allocator.
enable_language(CXX)
include(arqulators/cmake/gfx.cmake)
arqulators_gfx()
arqulators_spirv(arq_psx src/shaders/draw.vert src/shaders/draw.frag src/shaders/blit.vert src/shaders/blit.frag)
# draw.frag built a second time as fetch_draw.frag.h, reading VRAM's image under each pixel it draws
# (framebuffer fetch)
arqulators_spirv(arq_psx src/shaders/draw.frag DEFINES FETCH PREFIX fetch_)
target_link_libraries(arq_psx PUBLIC arqulators-gfx)
set(ARQ_PSX_LINKER_LANGUAGE CXX)

add_executable(psxrun tests/psxrun.c)
set_target_properties(psxrun PROPERTIES LINKER_LANGUAGE ${ARQ_PSX_LINKER_LANGUAGE})
target_include_directories(psxrun PRIVATE libretro)
target_link_libraries(psxrun arq_psx)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
	target_link_libraries(psxrun rt)
endif()

add_library(arq_psx_libretro SHARED libretro/libretro.c)
target_link_libraries(arq_psx_libretro arq_psx arqulators-libretro)
set_target_properties(arq_psx_libretro PROPERTIES PREFIX "" C_VISIBILITY_PRESET hidden LINKER_LANGUAGE ${ARQ_PSX_LINKER_LANGUAGE})

# arq_psx_archives, the same core taking .zip and .7z unopened: a zipped .cue keeps its .bin, at the cost of
# achievements identifying the disc (built with arq_psx for each release)
add_library(arq_psx_archives_libretro SHARED libretro/libretro.c)
target_compile_definitions(arq_psx_archives_libretro PRIVATE ARQ_PSX_ARCHIVES)
target_link_libraries(arq_psx_archives_libretro arq_psx arqulators-libretro)
set_target_properties(arq_psx_archives_libretro PROPERTIES PREFIX "" C_VISIBILITY_PRESET hidden LINKER_LANGUAGE ${ARQ_PSX_LINKER_LANGUAGE})

# A public-libretro-API regression using generated test ROMs (no user BIOS or games).
add_executable(bios-options-test EXCLUDE_FROM_ALL tests/bios-options.c)
target_include_directories(bios-options-test PRIVATE libretro)
target_link_libraries(bios-options-test PRIVATE arq_psx_libretro)

add_executable(controller-options-test EXCLUDE_FROM_ALL tests/controller-options.c)
target_include_directories(controller-options-test PRIVATE libretro)
target_link_libraries(controller-options-test PRIVATE arq_psx_libretro arq_psx)
set_target_properties(controller-options-test PROPERTIES LINKER_LANGUAGE ${ARQ_PSX_LINKER_LANGUAGE})

add_executable(gpu-progressive-test EXCLUDE_FROM_ALL tests/gpu-progressive.c)
target_link_libraries(gpu-progressive-test PRIVATE arq_psx)
set_target_properties(gpu-progressive-test PROPERTIES LINKER_LANGUAGE ${ARQ_PSX_LINKER_LANGUAGE})

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
	add_executable(hardware-unload-test EXCLUDE_FROM_ALL tests/hardware-unload.c)
	target_include_directories(hardware-unload-test PRIVATE libretro)
	target_link_libraries(hardware-unload-test PRIVATE arq_psx_libretro arq_psx)
	set_target_properties(hardware-unload-test PROPERTIES LINKER_LANGUAGE ${ARQ_PSX_LINKER_LANGUAGE})
	add_executable(jit-handlers-test EXCLUDE_FROM_ALL tests/jit-handlers.c)
	target_link_libraries(jit-handlers-test PRIVATE arq_psx)
	set_target_properties(jit-handlers-test PROPERTIES LINKER_LANGUAGE ${ARQ_PSX_LINKER_LANGUAGE})
endif()

if(ARQ_PSX_APP)
	set(APP_VULKAN_ARGS)
	if(ARQ_PSX_LINKER_LANGUAGE STREQUAL "CXX")
		set(APP_VULKAN_ARGS VULKAN_INCLUDE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/arqulators/deps/vulkan/include)
	endif()
	arqulators_app(arq_psx-app DESCRIPTOR ${CMAKE_CURRENT_SOURCE_DIR}/app.cmake
		SOURCES libretro/libretro.c app/hooks.c INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/libretro
		LIBS arq_psx arqulators-libretro ${APP_VULKAN_ARGS})
	target_compile_definitions(arq_psx-app PRIVATE ARQ_PSX_ARCHIVES)
	set_target_properties(arq_psx-app PROPERTIES LINKER_LANGUAGE ${ARQ_PSX_LINKER_LANGUAGE})
	if(ARQ_PSX_LINKER_LANGUAGE STREQUAL "CXX" AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
		# Find SDL the same way arqulators_app does, since arqulators_app doesn't pass on what it found.
		if(NOT SDL2_LIBRARY)
			find_package(PkgConfig REQUIRED)
			pkg_check_modules(SDL2 REQUIRED sdl2)
			set(SDL2_LIBRARY ${SDL2_LINK_LIBRARIES})
		endif()
		add_executable(vulkan-frontend-test EXCLUDE_FROM_ALL tests/vulkan-frontend.c
			arqulators/app/hw.c arqulators/app/vulkan.c)
		target_include_directories(vulkan-frontend-test PRIVATE
			$<TARGET_PROPERTY:arq_psx-app,INCLUDE_DIRECTORIES>)
		target_compile_definitions(vulkan-frontend-test PRIVATE ARQULATORS_APP_VULKAN)
		target_link_libraries(vulkan-frontend-test PRIVATE arq_psx arqulators-libretro arqulators-archive ${SDL2_LIBRARY} ZLIB::ZLIB)
		set_target_properties(vulkan-frontend-test PROPERTIES LINKER_LANGUAGE CXX)
	endif()
endif()

add_executable(openbios-card-test EXCLUDE_FROM_ALL tests/openbios-card.c)
target_link_libraries(openbios-card-test PRIVATE arq_psx)
set_target_properties(openbios-card-test PROPERTIES LINKER_LANGUAGE ${ARQ_PSX_LINKER_LANGUAGE})

enable_testing()
foreach(card_case card-patch-boundary patch-diagnostics format failure transfer checksum rename load allocation chain recovery remapping load-removal api kernel load-change browser browser-icons audio devices change callback repair metadata metadata-ambiguous)
	add_test(NAME openbios-card-${card_case} COMMAND openbios-card-test ${card_case})
endforeach()

add_executable(cd-speed-test EXCLUDE_FROM_ALL tests/cd-speed.c)
target_include_directories(cd-speed-test PRIVATE libretro)
target_link_libraries(cd-speed-test PRIVATE arq_psx_libretro arq_psx)
set_target_properties(cd-speed-test PROPERTIES LINKER_LANGUAGE ${ARQ_PSX_LINKER_LANGUAGE})
add_test(NAME cd-speed COMMAND cd-speed-test)

add_test(NAME openbios-cd-speed COMMAND openbios-card-test cdread)
