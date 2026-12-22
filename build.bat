@echo off
rem Loads the MSVC environment (so nvcc finds cl.exe), then runs make.
rem Usage: build.bat [target]     e.g. build.bat run
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
mingw32-make %*
