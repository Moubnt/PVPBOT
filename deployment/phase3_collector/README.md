# PVPBOT 玩家对战采集器 1.1 · PlayerCollector

**F11 开始连续录制，F10 停止并保存。** 只想对战就不用安装。可录真人对真人或真人对模型，无需泳池模组、配对码或局号，对方无需安装。

## 录制和分享

1. **先征得双方同意。** 只在隔离私房使用，不在官方联机环境运行。在 Windows 10/11 x64 上完整解压到本机可写、不会自动同步的文件夹。先关闭这台电脑上的代打面板，再双击 `玩家对战采集器.cmd`。
2. 先打开「键位设置」，按本机游戏键位填写并保存。看到「已就绪」后，切回游戏，按 **F11** 开始会话。锁定有效对手后开始采样，确认红色「正在采集」提示。可以连续打多局。失锁、倒下或切出时暂停，回到游戏并重新锁定原对手后续录。
3. 按 **F10** 或点「停止并保存」。**输入文字、打开聊天或进菜单前先停录**，部分浮层里的战斗按键仍可能被记录。换对手或重启游戏时，请结束旧会话再重新开始。
4. 在「真人对战数据」里选中会话并点「预览」。每次会话可分成多个片段。愿意分享时点「导出会话」，选另一个本地文件夹，每次会话导出一个 ZIP。文件未加密，如愿提供给三期训练和评估，请在双方同意后仅将导出的 ZIP 私下发到 2206053069@qq.com。请勿发到公开 Issues。「删除本机记录」不会删除已导出的副本。

**采集范围**　仅在主动录制、游戏位于前台且锁定有效时，采集本机已配置的战斗动作和双方可见状态，包括血量、精力、动画与相对位置。看不到对手按键，不保存角色名，不录屏、不录音、不代打、不自动上传。

**键位设置**　可以选择单键、鼠标侧键，也可填 Shift+鼠标左键。一个动作有两个键时用 | 分隔，如 ←|Shift+鼠标左键。方向和冲刺请用独立按键。地图键也要对应。F11/F10 有冲突可改为其他 F 键。录制期间不能改。只保存动作名，不导出键位文件。暂不支持手柄、滚轮和宏。

无法开始时，请确认只运行了一个游戏进程，游戏与采集器的权限匹配，游戏在前台。无需关闭系统保护。

方向键预设使用 Shift 蹲伏、← 重击、→ 战技。如果游戏用 Shift 蹲伏，请勿套用 Shift + 鼠标预设。先在游戏内检查实际动作。

右上角点 English 切换语言，点中文切回。软件会记住选择。下文快捷键以默认值为例。

## English

**F11 starts a session. F10 stops and saves it.** This optional recorder works against humans or bots. It needs no mod, pairing code or match number. Your opponent doesn't have to install it.

1. **Ask everyone first.** Use an isolated private room and stay out of official online play. Extract the entire ZIP to a writable local folder on Windows 10/11 x64 outside cloud sync. Close the Runner on this PC and open `玩家对战采集器.cmd`.
2. Open **键位设置 (Key bindings)**, match your in-game controls and save. When you see **已就绪 (Ready)**, switch to the game and press **F11**. Lock on to a player and look for **正在采集 (Recording)** in red. You can play multiple duels. Recording pauses on death, loss of lock-on or switching windows. Return to the game and lock on to the same opponent to resume.
3. Press **F10** or click **停止并保存 (Stop and save)**. **Stop before typing, opening chat or using menus.** Some overlays still register combat keys. End the session before changing opponents or restarting the game.
4. In **真人对战数据 (Player data)**, select a session and click **预览 (Preview)**. A session can contain multiple segments. To share it, click **导出会话 (Export session)** and choose another local folder. Each session exports as one unencrypted ZIP. With both players' consent, email only the exported ZIP to 2206053069@qq.com for future training and evaluation. Do not post it in public issues. **删除本机记录 (Delete local data)** leaves exported copies intact.

**What's recorded?** During an active session, the tool samples your designated combat inputs and both fighters' visible state, including HP, stamina, animations and relative positions. The game must have focus and a valid target lock. The tool can't see your opponent's keys. It doesn't store character names, capture video or audio, control the game or upload your files.

**Key bindings.** Select a key, a mouse button (including X1/X2), or enter a chord such as Shift+LMB. Separate two alternatives with |, e.g. Left|Shift+LMB. Keep movement and sprint on independent keys. Match the map key too. You may change F11/F10 to other function keys. Edit only while idle. Exports include logical actions, not the local key map. No controller, wheel or macro support.

If recording won't start, check that one game instance is running, the game and recorder have matching permissions and the game has focus. Leave system protections on.

[构建和测试 · Build and test](BUILD.md) · [依赖说明 · Dependencies](依赖说明.md)

The arrow preset uses Shift to crouch, Left for heavy attack and Right for skill. If Shift is crouch, avoid the Shift + mouse preset. Check actual moves in the game.

Open `run.cmd` and click **English** in the header. Your choice is saved locally. Hotkeys below the title follow your bindings. LMB/RMB/MMB mean left/right/middle mouse button. X1/X2 are side buttons.
