@rem
@rem Copyright 2015 the original author or authors.
@rem
@rem Licensed under the Apache License, Version 2.0 (the "License");
@rem you may not use this file except in compliance with the License.
@rem You may obtain a copy of the License at
@rem
@rem      https://www.apache.org/licenses/LICENSE-2.0
@rem
@rem Unless required by applicable law or agreed to in writing, software
@rem distributed under the License is distributed on an "AS IS" BASIS,
@rem WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
@rem See the License for the specific language governing permissions and
@rem limitations under the License.
@rem

@if "%DEBUG%"=="" @echo off
@rem ##########################################################################
@rem
@rem  Gradle startup script for Windows
@rem
@rem ##########################################################################

@rem Set local scope for the variables with windows NT shell
if "%OS%"=="Windows_NT" setlocal

set DIRNAME=%~dp0
if "%DIRNAME%"=="" set DIRNAME=.
@rem This is normally unused
set APP_BASE_NAME=%~n0
set APP_HOME=%DIRNAME%

@rem Resolve any "." and ".." in APP_HOME to make it shorter.
for %%i in ("%APP_HOME%") do set APP_HOME=%%~fi

@rem Add default JVM options here. You can also use JAVA_OPTS and GRADLE_OPTS to pass JVM options to this script.
set DEFAULT_JVM_OPTS="-Xmx64m" "-Xms64m"

@rem Find java.exe
if defined JAVA_HOME goto findJavaFromJavaHome

set JAVA_EXE=java.exe
%JAVA_EXE% -version >NUL 2>&1
if %ERRORLEVEL% equ 0 goto execute

echo. 1>&2
echo ERROR: JAVA_HOME is not set and no 'java' command could be found in your PATH. 1>&2
echo. 1>&2
echo Please set the JAVA_HOME variable in your environment to match the 1>&2
echo location of your Java installation. 1>&2

goto fail

:findJavaFromJavaHome
set JAVA_HOME=%JAVA_HOME:"=%
set JAVA_EXE=%JAVA_HOME%/bin/java.exe

if exist "%JAVA_EXE%" goto execute

echo. 1>&2
echo ERROR: JAVA_HOME is set to an invalid directory: %JAVA_HOME% 1>&2
echo. 1>&2
echo Please set the JAVA_HOME variable in your environment to match the 1>&2
echo location of your Java installation. 1>&2

goto fail

:execute
@rem Setup the command line

@rem fastconv: the wrapper jar is a gitignored binary; materialize it on demand
@rem from an installed Gradle, pinned to the same distribution as the wrapper.
set GRADLE_VERSION=8.11.1
set GRADLE_WRAPPER_JAR=%APP_HOME%\gradle\wrapper\gradle-wrapper.jar
set GRADLE_WRAPPER_JAR_SHA256=2db75c40782f5e8ba1fc278a5574bab070adccb2d21ca5a6e5ed840888448046
set GRADLE_DISTRIBUTION_SHA256=f397b287023acdba1e9f6fc5ea72d22dd63669d59ed4a289a29b1a76eee151c6
if exist "%GRADLE_WRAPPER_JAR%" goto wrapperReady
where gradle >nul 2>nul
if errorlevel 1 (
    echo gradle-wrapper.jar is missing and no 'gradle' executable is on PATH. 1>&2
    echo Generate it once with Gradle %GRADLE_VERSION%: 1>&2
    echo   gradle --project-dir "%APP_HOME%" wrapper --gradle-version %GRADLE_VERSION% --gradle-distribution-sha256-sum %GRADLE_DISTRIBUTION_SHA256% 1>&2
    goto fail
)
set WRAPPER_TMP=%TEMP%\fastconv-gradle-wrapper-%RANDOM%%RANDOM%
mkdir "%WRAPPER_TMP%" >nul 2>nul
if errorlevel 1 goto wrapperBootstrapFailed
type nul > "%WRAPPER_TMP%\settings.gradle"
call gradle --project-dir "%WRAPPER_TMP%" wrapper --no-daemon --gradle-version %GRADLE_VERSION% --gradle-distribution-sha256-sum %GRADLE_DISTRIBUTION_SHA256%
if errorlevel 1 goto wrapperBootstrapFailed
set ACTUAL_WRAPPER_SHA256=
for /f "skip=1 delims=" %%H in ('certutil -hashfile "%WRAPPER_TMP%\gradle\wrapper\gradle-wrapper.jar" SHA256') do (
    if not defined ACTUAL_WRAPPER_SHA256 set ACTUAL_WRAPPER_SHA256=%%H
)
if defined ACTUAL_WRAPPER_SHA256 set ACTUAL_WRAPPER_SHA256=%ACTUAL_WRAPPER_SHA256: =%
if /I not "%ACTUAL_WRAPPER_SHA256%"=="%GRADLE_WRAPPER_JAR_SHA256%" (
    echo gradle-wrapper.jar checksum mismatch: expected %GRADLE_WRAPPER_JAR_SHA256%, got %ACTUAL_WRAPPER_SHA256%. 1>&2
    goto wrapperBootstrapFailed
)
if not exist "%APP_HOME%\gradle\wrapper" mkdir "%APP_HOME%\gradle\wrapper" >nul 2>nul
move /y "%WRAPPER_TMP%\gradle\wrapper\gradle-wrapper.jar" "%GRADLE_WRAPPER_JAR%" >nul
if errorlevel 1 goto wrapperBootstrapFailed
rmdir /s /q "%WRAPPER_TMP%"
set WRAPPER_TMP=
goto wrapperReady

:wrapperBootstrapFailed
if defined WRAPPER_TMP rmdir /s /q "%WRAPPER_TMP%" 2>nul
goto fail

:wrapperReady
set CLASSPATH=%APP_HOME%\gradle\wrapper\gradle-wrapper.jar


@rem Execute Gradle
"%JAVA_EXE%" %DEFAULT_JVM_OPTS% %JAVA_OPTS% %GRADLE_OPTS% "-Dorg.gradle.appname=%APP_BASE_NAME%" -classpath "%CLASSPATH%" org.gradle.wrapper.GradleWrapperMain %*

:end
@rem End local scope for the variables with windows NT shell
if %ERRORLEVEL% equ 0 goto mainEnd

:fail
rem Set variable GRADLE_EXIT_CONSOLE if you need the _script_ return code instead of
rem the _cmd.exe /c_ return code!
set EXIT_CODE=%ERRORLEVEL%
if %EXIT_CODE% equ 0 set EXIT_CODE=1
if not ""=="%GRADLE_EXIT_CONSOLE%" exit %EXIT_CODE%
exit /b %EXIT_CODE%

:mainEnd
if "%OS%"=="Windows_NT" endlocal

:omega
