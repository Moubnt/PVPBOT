# PVPBOT 私人对练面板 · Runner

[English](#english)

**F11 接管并开始对战，F10 立即停控。** 默认选 V2254 进攻版，想练习更谨慎的对手可选 V2255 保守版。两个模型都在这个包里，均[仅限非商业使用](MODEL_LICENSE.md)，禁止转卖、捆绑销售、接入收费工具或提供收费代打。

## 开始对练

下文使用默认快捷键。

1. 双方同意后，用各自的游戏进入隔离私房。请勿在官方联机环境运行。用 Windows x64 把 ZIP 完整解压到可写文件夹，同一台电脑先关闭玩家采集器和其他控制程序。
2. 双击 `run.cmd` 打开面板，在右上角切换中文或 English。在「键位设置」按**运行模型这台电脑**的游戏键位填写，保存后再载入模型。方向和冲刺请用独立按键。重击、战技优先选独立键，也支持 Shift+鼠标组合。互动、随身包和地图也要核对。F11/F10 冲突可换其他 F 键。改键前先卸载模型。无需改游戏设置，暂不支持手柄、滚轮和宏。无需先按 E＋1 刷新、开启 Buff 或穿指定装备。训练使用中等负重，双手共持火焰枪小刺。
3. 从下拉框选择版本，点「载入模型」。面板不检查泳池版本。首次载入会从 Emilia 维护的帧表站下载五份 1.17 数据，在本机转换并校验。请先阅读[原站条款](https://er-frame-data.nyasu.business/tos)。校验通过后可离线载入，两版共用同一份帧表。F11 变亮并显示「就绪」后再开始。
4. 征得双方同意后再记录。默认勾选「对战时在本机保存模型数据」，只想切磋可取消。切回游戏，手动锁定对手，按 **F11** 开始接管，按 **F10** 立即停控并停录。
5. **再打一局**　丢锁、切换目标、切出游戏或角色倒下时，面板停止控制并松键，模型仍在。准备好后重新锁定，再按 F11。**换模型**　先按 F10，点「卸载模型」，再选择另一版并载入。

**无法联网时**　双击 `import_frames.cmd`，选择你有权使用的 1.17 原始数据目录。目录里需要 `animations.json`、`attacks.json`、`ToughnessParam.json`、`EquipParamWeapon.json`、`Bullet.json`。导入后可运行 `test.cmd`，出现 `UI_OK` 和 `PASS` 表示界面与模拟推理自检通过。

「打开记录文件夹」可查看本机的 `runs/duel/模型对战数据/`。每次接管各存一份战斗数据，不录屏、不录音、不自动上传。请勿分享未完成的 `.part` 文件或整个运行目录。无法确认终局血量时，胜负显示为「未判定」。

若无法就绪，请核对游戏状态、启动方式及操作权限。若面板提示松键失败，请检查按键状态并退出面板。游戏补丁若改动小刺的判定或取消时机，需复核帧表并重新测试。

方向键预设使用 Shift 蹲伏、← 重击、→ 战技。如果游戏用 Shift 蹲伏，请勿套用 Shift + 鼠标预设。先在游戏内检查实际动作。 若游戏区分左右键，请分别填 `LShift / RShift`、`LCtrl / RCtrl` 或 `LAlt / RAlt`，例如 `LShift+鼠标左键`。同一类不要混用 `Shift` 和 `LShift`。

**CPU 性能参考**　游戏和代打端在同一台搭载 **Intel Core i5-13600KF** 的电脑上运行。V2254 两局实测中，单次决策最长约 9 毫秒，每拍预算约 33 毫秒。最低配置尚未测定。载入时会自动测速，若面板出现红色延迟提示，请先关闭高负载程序，并检查游戏是否卡顿。

## English

**F11 starts bot control. F10 stops it immediately.** These are the default hotkeys.

**V2254 (Aggressive)** is the default and keeps up pressure at close range. **V2255 (Conservative)** picks its openings more cautiously. Both are included and [licensed for noncommercial use only](MODEL_LICENSE.md). Do not resell them, bundle them with paid products or use them in paid tools or services.

1. With everyone's consent, join an isolated private room using your own copies of the game. Keep the Runner out of official online play. Extract the entire ZIP to a writable folder on Windows x64. Close PlayerCollector and other controllers on this PC.
2. Open `run.cmd` and select **English** at the top right before loading a model. Open **键位设置 (Key bindings)** in the panel and match the keys on the PC running the model. Keep movement and sprint on independent keys. Check interact, pouch and map. Use a dedicated key if available, or a chord such as Shift+LMB. F11/F10 can be reassigned. Unload before editing. The tool leaves game settings intact. Controllers, wheel and macros are unsupported. No character reset, buff or specific gear is required. The bot trained at medium load with a two-handed Cleanrot Knight's Sword and Flame Spear.
3. Choose a version and click **载入模型 (Load model)**. Runner 1.1 does not check the mod version. On first load, the Runner downloads five 1.17 files from Emilia’s frame data site, converts them and verifies them locally. Read the [site terms](https://er-frame-data.nyasu.business/tos) first. Both models can then load offline using the same files. Wait for **就绪 (Ready)** and an active F11 indicator.
4. Record only with everyone's permission. To play without saving match data, clear **对战时在本机保存模型数据 (Save model data locally)**. Switch to the game, lock on to the other player and press **F11** to start. **F10** stops bot control and recording.
5. If you lose lock-on, change targets, switch windows or a character dies, the Runner releases the controls and keeps the model loaded. Lock on again and press **F11** for the next duel. To change models, press **F10**, click **卸载模型 (Unload model)**, then choose and load the other version.

**CPU performance.** We ran the game and Runner on one PC with an **Intel Core i5-13600KF**. Across two V2254 duels, the slowest decision took about 9 ms within a 33 ms budget per tick. We haven’t established a minimum CPU requirement. Runner checks performance on load. If a red warning appears, close resource-intensive apps and check for game stutter.

**Offline import.** Run `import_frames.cmd` and select a folder containing the five authorized 1.17 source files listed above. Run `test.cmd` and look for `UI_OK` and `PASS` to confirm the interface and simulated inference checks passed.

Click **打开记录文件夹 (Open recordings)** to find the local files in `runs/duel/模型对战数据/`. The Runner saves combat data per session without recording video or audio or uploading files. Keep incomplete `.part` files and the full program folder private. An unconfirmed outcome appears as **未判定 (Undetermined)**.

If the Runner isn't ready, check the game state, launch method and permissions. If key release fails, check the controls and exit the panel. If a patch changes hit detection or cancel timing for this sword, recheck the frame data and retest the models.

感谢 Emilia 和 [Elden Ring Frame Data Explorer](https://er-frame-data.nyasu.business/) 的贡献者。帧数据和人工标签适用[原站条款](https://er-frame-data.nyasu.business/tos)，禁止商用及营销分析。

Thanks to Emilia and the contributors to Elden Ring Frame Data Explorer. The [site terms](https://er-frame-data.nyasu.business/tos) cover the frame data and manual labels and prohibit commercial use and marketing analysis.

The arrow preset uses Shift to crouch, Left for heavy attack and Right for skill. If Shift is crouch, avoid the Shift + mouse preset. Check actual moves in the game. If the game distinguishes left and right modifiers, use `LShift / RShift`, `LCtrl / RCtrl` or `LAlt / RAlt`, e.g. `LShift+LMB`. Avoid mixing a generic name with a side-specific one such as `Shift` and `LShift`.

LMB/RMB/MMB mean left/right/middle mouse button. X1/X2 are side buttons.
