@echo off
rem Builds genvu3.exe, the VU1 microcode recompiler, with MSVC.
rem Build the main project once first (its raylib headers are used), then run this from any prompt.
setlocal
for /f "usebackq tokens=*" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -property installationPath`) do set VS=%%i
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul
cd /d %~dp0
set R=%~dp0..\..\..\..
set RT=%R%\ps2xRuntime
cl /nologo /O2 /std:c++20 /EHsc /MD /DNDEBUG /DPS2_RUNTIME_LOGS=1 /D_ALLOW_KEYWORD_MACROS /bigobj ^
   /I"%RT%\include" /I"%RT%\src\lib\Kernel" /I"%RT%\src\lib\vu" /I"%R%\ps2xIOP\include" ^
   /I"%R%\out\build\_deps\raylib-src\src" ^
   genvu3.cpp "%RT%\src\lib\vu\ps2_vu1_core.cpp" "%RT%\src\lib\vu\ps2_vu1_lower.cpp" "%RT%\src\lib\vu\ps2_vu1_upper.cpp" ^
   /Fe:genvu3.exe
