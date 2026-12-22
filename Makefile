# Everything is built with nvcc (which drives MSVC cl.exe for host code).
# nvcc needs cl.exe in PATH, so run make through build.bat, which loads
# the Visual Studio environment first:   build.bat [target]
#
# Rule syntax:   target: prerequisites
#                <TAB>recipe

# Always run recipes with cmd.exe, so behaviour doesn't depend on whether
# a Unix `sh` (Git Bash) happens to be in PATH. This means recipes must use
# Windows commands (del, if exist...), not rm.
SHELL   = cmd.exe

NVCC    = nvcc
# sm_86 = RTX 3050 (compute capability 8.6). Use -arch=native to auto-detect.
ARCH    = -arch=sm_86
# -Xcompiler passes flags to cl.exe. /W3 = warnings.
NVFLAGS = -O3 $(ARCH) -Xcompiler "/W3"
TARGET  = physics_api.dll
# nvcc compiles .c as C and .cu as CUDA C++; both go into one DLL.
SRC     = physics_api.cu
HDR     = physics_api.h
# MSVC leaves these next to the DLL; Python doesn't need them.
JUNK    = physics_api.lib physics_api.exp

all: $(TARGET)

# $@ = target, $^ = all prerequisites. Headers are prerequisites too, so
# editing physics_api.h triggers a rebuild; filter-out keeps them off the
# command line.
# A rule can have several recipe lines; the second one removes the junk
# right after linking.
$(TARGET): $(SRC) $(HDR)
	$(NVCC) $(NVFLAGS) -shared -o $@ $(filter-out $(HDR),$^)
	for %%f in ($(JUNK)) do if exist %%f del /Q %%f

run: $(TARGET)
	python main.py

.PHONY: all run clean

clean:
	for %%f in ($(TARGET) $(JUNK)) do if exist %%f del /Q %%f
