# PVPBOT 玩家对战采集器 1.1 · PlayerCollector

**F11 开始连续录制，F10 停止并保存。** 只想和模型对战可以跳过这个软件。可录真人对真人或真人对模型，无需泳池模组、配对码或局号，对方无需安装。

1. **先征得双方同意。** 只在隔离私房使用，不在官方联机环境运行。将整个 ZIP 解压到 Windows 10/11 x64 本机可写、不会同步的文件夹。关闭本机代打面板，双击 `玩家对战采集器.cmd`。右上角可切换中英文。
2. 在「键位设置」里按游戏实际键位填写并保存，包括地图键。采集器不改游戏设置。出现「已就绪」后切回游戏，按 **F11**。锁定对手，确认红色「正在采集」。失锁、倒下或切出时暂停。回到游戏并重新锁定原对手后可续录多局。
3. 按 **F10** 或点「停止并保存」。**打字、打开聊天或菜单前先停录。** 部分浮层里的战斗键仍可能被记录。更换对手或重启游戏前也请先停止。
4. 在「真人对战数据」里选中会话，点「预览」查看各片段的双方血量、动画时钟和动作意图次数。动作是否打出要看动画。愿意分享时点「导出会话」，另选文件夹，每次会话生成一个未加密的 ZIP。经双方同意，可将 ZIP 私下发至 **2206053069@qq.com**，供三期训练和评估。请勿发到公开 Issues。删除本机记录不会删除已导出的副本。

**键位**　可选单键、鼠标键或组合键，如 `LShift+鼠标左键`。若游戏区分左右键，请分别填 `LShift / RShift`、`LCtrl / RCtrl` 或 `LAlt / RAlt`，例如 `LShift+鼠标左键`。同一类不要混用 `Shift` 和 `LShift`。同一动作可填两个按键，如 `←|Shift+鼠标左键`。方向和冲刺用独立键。默认方向键预设用 Shift 蹲伏、← 重击、→ 战技。若 Shift 用来蹲伏，请勿选 Shift + 鼠标预设。F11/F10 可换成其他 F 键。录制时不能改键。暂不支持手柄、滚轮或宏。

**采集范围**　只在主动录制、游戏在前台且锁定有效时记录本机战斗动作及双方血量、精力、动画与相对位置等状态。看不到对手按键，不导出键位文件，不保存角色名，不录屏、不录音、不代打、不自动上传。

无法开始时，请检查游戏是否在前台、只运行了一个实例、游戏与采集器权限是否一致。无需关闭系统保护。

## English

**F11 starts a session. F10 stops and saves it.** The collector is optional. It works for human or bot opponents without a mod, a pairing code or a match number. Your opponent needs no software.

1. **Ask everyone first.** Use isolated private duels only. Stay out of official online play. Extract the whole ZIP to a writable local folder outside cloud sync on Windows 10/11 x64. Close the Runner on this PC. Open `run.cmd` and click **English** in the header.
2. Open **Key bindings**, match the game settings including your map key and save. The collector leaves your game settings unchanged. When you see **Ready**, switch to the game and press **F11**. Lock on to a player. Look for **Recording** in red. Capture pauses on death, loss of lock or switching windows. Return to the game and lock on to the same player to resume.
3. Press **F10** or click **Stop and save**. **Stop before typing or opening chat or menus.** Some overlays still register combat keys. Stop before switching opponents or restarting the game.
4. Select a session under **Player data** and click **Preview** to check HP, animation timing coverage and input counts for each clip. Verify actual moves against the animations. To share, click **Export sessions** and choose another folder. Each session produces one unencrypted ZIP. With consent from both players, email the ZIP privately to **2206053069@qq.com** for training and evaluation. Keep files out of public issues. Deleting local data leaves exported copies intact.

**Key bindings**　Choose a key, a mouse button or a chord such as `LShift+LMB`. If the game distinguishes left and right modifiers, use `LShift / RShift`, `LCtrl / RCtrl` or `LAlt / RAlt`, e.g. `LShift+LMB`. Avoid mixing a generic name with a side-specific one such as `Shift` and `LShift`. Separate two alternatives with `|`, e.g. `Left|Shift+LMB`. Keep movement and sprint independent. The arrow preset uses Shift to crouch, Left for heavy attack and Right for skill. If Shift means crouch, avoid the Shift + mouse preset. LMB/RMB/MMB are left/right/middle mouse buttons. X1/X2 are side buttons. You can change F11/F10 to other function keys. Edit only while idle. Controllers, wheel scrolling and macros are unsupported.

**Recorded data**　During an active session, capture requires game focus and a valid lock. Files contain your combat actions and observed HP, stamina, animations and relative positions for both fighters. The tool cannot see your opponent’s keys. It does not export bindings, store character names, record audio or video, control the game or upload data.

If recording won't start, check that only one game instance is running, the game and recorder have matching permissions and the game has focus. Leave system protections on.

[构建和测试 · Build and test](BUILD.md) · [依赖说明 · Dependencies](依赖说明.md)
