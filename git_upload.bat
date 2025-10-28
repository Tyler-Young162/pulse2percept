@echo off
chcp 65001 >nul
echo 正在准备上传项目到GitHub...
echo.

REM 切换到项目目录
cd /d "%~dp0"

REM 检查git状态
echo 1. 检查当前git状态...
git status
echo.

REM 添加所有文件到暂存区
echo 2. 添加文件到暂存区...
git add .
echo.

REM 检查暂存区状态
echo 3. 检查暂存区状态...
git status
echo.

REM 创建提交
echo 4. 创建提交...
git commit -m "Initial commit: Upload pulse2percept project to GitHub"
echo.

echo 准备完成！现在请按照以下步骤在GitHub上创建仓库：
echo.
echo 步骤1: 访问 https://github.com/new
echo 步骤2: 仓库名称建议使用: pulse2percept
echo 步骤3: 选择 Public 或 Private（根据您的需要）
echo 步骤4: 不要勾选 "Add a README file"（因为我们已经有了）
echo 步骤5: 点击 "Create repository"
echo.
echo 创建仓库后，GitHub会显示推送命令，类似：
echo git remote add origin https://github.com/您的用户名/pulse2percept.git
echo git branch -M main
echo git push -u origin main
echo.
echo 请复制这些命令并在命令行中执行。
echo.
pause
