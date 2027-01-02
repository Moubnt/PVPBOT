# PVPBOT · Cleanrot Knight's Sword mirror duels with Flame Spear

[简体中文](README.md) · **English**

I wanted to train a reinforcement learning agent that could duel a human in *Elden Ring*. I picked one matchup to focus on. Both players wield a Cleanrot Knight's Sword with Flame Spear. In Phase 2, we recorded **18,989 model vs. model duels**, including training runs and evaluations with frozen weights. I also played **911 duels** against the models myself, including demonstrations. The bot now beats me in plenty of matches. I'm sharing the source code so others can build on the work.

**[Runner guide](deployment/phase3_runner/README.md) · [Optional data collection](deployment/phase3_collector/使用说明.md) · [Anonymized match results](research/duels.csv) · [Results audit script](research/audit.py)**

**V2254 and V2255 are for noncommercial use only.** You may not resell the models, bundle them with paid products, integrate them into paid tools, or use them to offer commercial services such as playing on someone else's behalf for a fee. The source code is MIT-licensed. The weights of both models, including converted and fine-tuned versions, are covered by the [noncommercial model license](deployment/phase3_runner/MODEL_LICENSE.md).

## Want to fight the bot?

Download the Windows x64 ZIP you need from **Releases** in this repository and extract the entire archive. For a duel against the bot, both players need the game. Training used Pool 2.0.3. Runner 1.1 does not check the mod version. Game state and frame data must still be compatible. Join the private room and lock on to your opponent manually. To reproduce our matchup, two-hand a Cleanrot Knight's Sword with Flame Spear. The standalone PlayerCollector works without the mod.

**Use these tools only in isolated private rooms with the informed consent of everyone involved.** Keep them out of official online play and matches with anyone who hasn't agreed to participate.

| Who it's for | Package | How to start and stop |
| --- | --- | --- |
| The person running the bot on their PC | [PVPBOT-Runner](deployment/phase3_runner/README.md) | Open `代打面板.cmd`, choose a model and click **载入模型 (Load model)**. The first load prepares the frame data online. Runner 1.1 does not check the mod version. Once it shows **就绪 (Ready)**, lock on in the game. Press **F11** to start bot control and recording, then **F10** to stop both. |
| Players who want to contribute their own gameplay data | [PVPBOT-PlayerCollector](deployment/phase3_collector/使用说明.md) | Optional. Once both players agree, press **F11** in the game to start a session. Recording requires the game in focus and a locked target. If you lose focus or lock, return to the game and lock on to the same opponent to resume. Press **F10** to stop and save. A session can span multiple duels and be exported as one ZIP. Human vs. human matches work too. |

**Both models come in the same Runner ZIP.** Choose one from the dropdown before clicking **载入模型 (Load model)**.

- **V2254 进攻版 (Aggressive)** is the default. It keeps up the pressure at close range and looks for openings as the opponent rolls or recovers.
- **V2255 保守版 (Conservative)** is a little more selective about attacking and less likely to lead with a light attack.

To switch models, press **F10** to stop active play, click **卸载模型 (Unload model)**, then select and load the other version. Losing lock-on ends the current duel and leaves the model loaded. Lock on again and press **F11** when you're ready for another duel.

**If you just want to fight the bot, you don't need PlayerCollector.** The two tools work independently. There's no pairing code or match number to enter. Run only one tool per PC at a time. By default, the Runner starts recording when you press F11. To spar without recording the exchange, clear **对战时在本机保存模型数据 (Save model data locally during duels)** before you start.

**Tools 1.1.** Choose files marked 1.1. The older v2254 assets lack these updates. Use the English / 中文 button in each new panel before loading or recording. Each app remembers its language locally.

**Combat behavior.** Both models keep their original weights. Runner uses the frozen evaluation sampler, decision loop and input scheduler from training. Default combat bindings use the original input backend. Custom bindings translate the final input. Hitstun, an animation change or stale timing evidence can still cancel a standing light attack after a stop. The policy samples actions, so similar openings can play out differently.

**Tested CPU.** We ran the game and Runner on the same PC with an **Intel Core i5-13600KF**. Across two V2254 duels, the slowest decision took about 9 ms within a 33 ms budget per tick. We haven’t established a minimum CPU requirement. Use the startup check and in-game performance readings in Runner to assess your PC.

**Performance.** Runner checks CPU inference time on load and tracks decision time and sampling intervals during play. Red warnings indicate severe or repeated delays. These warnings measure local delays and do not diagnose the other player's network latency.

**Custom controls (updated tools).** Each PC may use a different layout. Open **键位设置 (Key bindings)** and match the local game once. Runner sends the mapped controls and PlayerCollector stores action names. Game settings are untouched. F11/F10 are defaults and can be reassigned. Some actions allow modifier combinations. Movement and sprint require dedicated keys. Controllers, mouse wheels and macros are unsupported.

Neither ZIP includes the game or the mod. PlayerCollector records only designated combat inputs and match state. It doesn't capture your desktop or audio, and it doesn't upload your data automatically. Typing in the game can still trigger a combat key, so stop recording before you type. Before sharing a sample, agree on its use and how to send it. Keep match logs out of public GitHub issues.

**Optional data contributions.** With both players’ consent, preview the session in PlayerCollector, select **导出会话 (Export sessions)** and email only the exported ZIP to [2206053069@qq.com](mailto:2206053069@qq.com) for future model training and evaluation. Do not post it in Issues or include game saves or program folders.

**Frame data and compatibility.** The first time you click **载入模型 (Load model)**, the Runner downloads data from [Emilia's frame data site](https://er-frame-data.nyasu.business/about), then converts and verifies it locally. Subsequent loads work offline. Please read the [site's terms](https://er-frame-data.nyasu.business/tos) first. The ZIP doesn't include the site's dataset. If you're offline, the included import tool accepts the same version of the data from a source you're authorized to use. If a game patch changes the sword's hit detection, attack speed or cancel windows, the old frame data may become inaccurate. Check and update the affected entries, then retest the models.

## How the bot learns

1. **Split the controls into three groups.** I divided keyboard and mouse inputs into movement direction (WASD), sprinting (holding Space) and tactical actions such as rolling, attacking and guarding. The model can decide where to move, whether to sprint and when to attack separately. For example, it can chase me down, wait for my roll to end and then strike.
2. **Offer choices when they can affect the outcome.** The program keeps track of both fighters. While an animation still locks the character into a move, it temporarily rules out follow-ups that can't come out yet. When an attack is coming, it compares the attack's active frames with the invincibility window of a roll. Once a roll is available, the model still chooses whether to roll and in which direction.
3. **Read the fight directly from game state.** The model never sees the screen. Two of its most important inputs are the animation IDs and playback positions of both fighters. Together they tell the program which frame data to look up and how far each move has progressed. How long until the opponent's sword can deal damage? How much longer before I can roll out of recovery? The program also reads position, facing, HP and stamina for both fighters and calculates their distance, relative positions and directions of movement.
4. **Why skip the screen?** I tried training from the game image first. My GPU could barely run the game and train a vision model at the same time, even at the lowest resolution. By then the sword was just a thin line. It would have taken a lot of work just to recognize the opponent's move and tell when the tip would reach me. Switching to combat data from the game sped up training considerably, and the bot started improving soon afterward.
5. **Separate the choice of a technique from its execution.** I programmed the input timing for a key technique in this matchup, the guard cancel. The model still has to decide when to use it, which direction to move in and whether to keep up the pressure afterward.
6. **Learn from both sides of an exchange.** Because both fighters use the same weapon, we could train on both sides of later matches, whether the bot faced another model or a human. When one fighter punishes a missed attack, we can look at when the defender lost the chance to dodge and how the attacker made the first strike miss. Human players can do things the bot's input rules in step 2 don't allow. We use a human move as a demonstration only if the bot can execute it and reproduce the observed result.

<details>
<summary><strong>Input restrictions and the trade-offs we made during training</strong></summary>

### Which mistakes could I spare the bot?

I didn't want the bot to take hit after hit just to learn that reversing direction mid-sprint can make it stumble. I tested some troublesome inputs in the game myself and used the results to narrow its choices.

- **Sharp turns while sprinting.** During ordinary movement, the bot can't switch straight from sprinting forward with W to moving backward with S. It can turn in 45-degree steps, starting diagonally left or right, or stop before changing direction.
- **Short taps of Space.** Sprinting and rolling share a key. The bot might want to sprint a couple of steps and end up rolling because it released Space too soon. For ordinary sprinting, we prevent the bot from releasing the key for 1.4 seconds. A deliberate roll takes priority and can interrupt that hold.
- **Running attack direction.** To reduce attacks that veer off to the side or behind the bot, running lights and running heavies are available only while moving forward or diagonally forward. Even then, the bot can keep chasing or wait.

These constraints cut down on trial and error. They also keep the bot from exactly reproducing some of the small shifts in position a human can make with a short sprint. We had to account for that when we started training on human demonstrations.

### Reaction rolls came early. Roll catches came later.

When we started training rolls, I used frame data to rule out timings at which a roll couldn't dodge the incoming attack. The bot quickly learned to wait for an attack and roll on reaction.

That created a blind spot in self-play. Both bots tended to roll on reaction. Human players sometimes roll as soon as they see someone rushing toward them, or buffer a roll the instant they take the first hit. The bots rarely saw either situation, so they got very little practice catching rolls.

Once I started fighting the bot myself, it gradually learned to take those openings. In V2254's last set of six duels, it caught the end of my roll twice with a running heavy. The logs show that it had picked the attack one or two decision steps before it saw me start rolling. Those two catches looked like reads.

### Why did we drop the range estimates we derived from frame data?

Frame data tells us when a strike becomes active. Could we combine that with the distance between the fighters, knockback and movement speed to predict whether the blade would reach?

We tried it. The calculation sometimes overestimated how far the opponent could get away. It counted the knockback from a hit and then assumed the opponent could immediately retreat at full speed. That ruled out light attacks that still had a chance to connect. We removed the range restriction, kept frame data for timing and let the model learn spacing from actual fights.

### Why did the bot still get hit after we got guard cancels working?

In this matchup, I often tap guard as my previous attack recovers, then follow up with a regular light attack. We tuned that input sequence by hand in the game. Once the model chose a guard cancel, the program could reliably execute it.

Sometimes I also turn slightly back and to the side during the cancel. The other player's blade passes in front of me, and I turn back to punish the whiff. The early controller made the bot face straight ahead as soon as it pressed guard. It had the timing right but lost that little step.

We later let the bot keep its chosen direction during the cancel. When comparing a demonstration with the bot's attempt, we checked the resulting attack and went frame by frame through the turn, the distance moved and the moment the strike began.

### What can each side learn from the same exchange?

Suppose I take half a step back, let the bot's thrust fall short and hit it during recovery. From the bot's side, we rewind to the moment it committed to the attack and look at the spacing and timing. From my side, that half-step is worth learning too. Copy just the final light attack and you miss the move that created the opening.

We review both perspectives together. On the model side we keep the available choices and the probability of selecting each one. On the human side we reconstruct the action from keyboard and mouse inputs, the actual animation and the distance moved. We compute a separate training target for each side.

The V2254 training round used 269 distinct duels. We had usable model data from 198 and human data from 259, with both perspectives available for 188. When we compared three training approaches, we split the data by whole duels so both perspectives of a match always stayed in the same group.

</details>

## How did it do?

The results below cover **V2254 (Aggressive)** only. I played **15 duels** against it in three sets. Its weights stayed frozen throughout. It won 12 duels and I won 3. Across all 15, the bot dealt **8,024 more damage** than I did.

| Fighter | Wins | Damage dealt | Recovery punishes |
| --- | ---: | ---: | ---: |
| V2254 | 12 | 49,293 | 21 |
| Me | 3 | 41,269 | 18 |

I chose V2254 for its ability to spot openings while keeping up pressure at close range. That aggression came at a cost. I caught it in recovery 18 times. If you get a read on its rhythm, you can interrupt its attacks at a range of distances.

- **Lock-on.** The bot stayed locked on to its opponent throughout training and playtesting. It never deliberately breaks lock-on. I sometimes played unlocked myself. We haven’t tested how the bot would perform without lock-on.
- **Equip load.** We trained and playtested at medium load. We haven't tested light or heavy load. Changing gear may affect performance.
- **Fighting distance.** We focused on offense and defense at typical engagement distances. We didn't specifically train the bot to close the gap or apply pressure from farther out. At five or six meters, it sometimes moves back and forth and occasionally throws a running heavy before it's in range.
- **Network latency.** All training in this phase took place on a local network with about 1 ms of latency between the two PCs. That figure excludes model inference and game response time. When I tried the bot with other players, I noticed some effect from changes in latency. We haven't systematically tested other network conditions.
- **Test conditions.** I was the only opponent in the table. How often I tested particular moves, how familiar I was with the bot and how tired I felt all varied between sets. These results describe those matches alone.
- **Familiarity with my playstyle.** I fought the bot a lot in the later stages of training. It may have picked up on my habits, like the distance I like to attack from or when I tend to roll early. It may be particularly good at countering me and perform differently against someone with a different style.

<details>
<summary><strong>Both builds and their in-game stats</strong></summary>

I used the earlier build for most of Phase 2. Later I changed the setup on purpose to see whether the bot could keep its rhythm. I didn't notice a clear drop in performance. We changed both gear and attribute allocations at the same time, though, and we didn't run a controlled comparison.

Both builds two-hand a Cleanrot Knight's Sword with the Fire affinity and the Flame Spear skill. The right column shows the release playtest setup. From the middle of training onward, both sides always had matching gear and stats. By the end, I was struggling to beat the bot on equal footing.

| Slot | Early training | Release playtest |
| --- | --- | --- |
| Shield on back | None | Great Turtle Shell |
| Head | Banished Knight Helm | Divine Beast Head |
| Chest | Banished Knight Armor | Fire Prelate Armor |
| Hands | Rakshasa Gauntlets | Fire Prelate Gauntlets |
| Legs | Bull-Goat Greaves | Fire Prelate Greaves |
| Talismans | Spear Talisman, Two-Handed Sword Talisman, Crimson Amber Medallion +3, Bull-Goat's Talisman | Spear Talisman, Two-Handed Sword Talisman, Crimson Amber Medallion +3, Two-Headed Turtle Talisman |

I don't have a complete screenshot of the early equipment screen. We inferred the armor from footage, equip load and poise, and reconstructed the talismans from tests of the single-PC sparring prototype around the same time. The stats below are the in-game values with gear equipped, including equipment bonuses.

| Stat | Early training | Release playtest |
| --- | ---: | ---: |
| Level | 125 | 125 |
| Vigor | 60 | 60 |
| Mind | 10 | 9 |
| Endurance | 34 | 50 |
| Strength | 62 | 54 |
| Dexterity | 13 | 13 |
| Intelligence | 9 | 7 |
| Faith | 9 | 8 |
| Arcane | 7 | 11 |
| Equip load / maximum | 52.5 / 82.8 | 71.6 / 105.2 |
| Load category | Medium | Medium |
| Poise | 105 | 95 |

</details>

The [anonymized match data](research/duels.csv) includes the comparison matches we used to choose the release model. Filter the `version` column to `2254` for the 15 duels above. Net damage is damage dealt minus damage taken. Healing is tracked separately. To reproduce the totals, run this command from the repository root. It uses only the Python 3.12 standard library and doesn't launch the game.

```powershell
python -B research/audit.py
```

## Further research

**For Phase 3, I want to keep working on the same sword matchup.** I was the bot's most frequent opponent in Phase 2. Next I'd like to train a new model on match data volunteered by different players and see how well it times attacks and rolls against unfamiliar opponents, playstyles and network conditions.

If you'd like to build on this project, here are a few experiments worth trying.

### Change one fighter's weapon

- **Give the bot a different weapon.** Keep the observation and decision systems, then check the new weapon's moves, frame data and input timing. How much of the bot's experience transfers?
- **Keep the bot's sword and change the opponent's weapon.** How does the bot adjust its spacing and counterattacks when the other weapon has a different reach, rhythm and combo structure?

### What would the bot discover if we lifted some restrictions?

I ruled out a few options based on my own PvP experience to save training time. Could the bot find uses for moves that human players tend to dismiss?

- **Standing heavy attacks.** We disabled heavy attacks while standing or walking. Running and jumping heavies are still available. Could the model find the right spacing and timing for a standing heavy if given the chance?
- **Flame Spear.** The skill is available only when the weapon buff has less than 5 seconds left and the bot has at least 10 FP. How would it use the skill offensively if it could cast it at any point during the buff?
- **Jumping.** Partway through training, we set the probability of jumping to zero. We later taught the bot to jump again using human demonstrations. It now jumps occasionally and can choose to land without attacking. Would it develop a different style if it could explore jumping freely from the start?

### Could we spar with the bot on one PC?

We built a prototype mod for sparring in a single game window. A human controlled one character with a keyboard and mouse while the model controlled another independently. They could already fight, but the game still treated the bot as an NPC. That gave us two problems.

**Poise.** The same hit can stagger an NPC and a player differently. We used community PvP poise damage data to calibrate the Cleanrot Knight's Sword and Flame Spear move by move. With the test build, the results matched our two-PC tests for whether the first light attack staggered the target, whether the second could stagger it again and how much poise remained after taking a hit during Flame Spear's hyper armor.

**Lock-on.** The player could lock on to the bot. The bot couldn't lock on to the player the way a human-controlled character could. We scripted facing corrections, but the bot still missed thrusts when circling behind an opponent at close range or following a sideways roll. We never solved that problem, so we didn't release the single-PC mod.

One way to pick up this work would be to give the bot independent player-style lock-on. Use two-PC duels as a reference and compare facing while circling, where each roll ends and the direction of the next strike.

## Acknowledgments

Special thanks to [Emilia (sovietspaceship)](https://nyasu.business/posts) for developing the [Elden Ring Frame Data Explorer](https://er-frame-data.nyasu.business/), and to the community contributors who compiled the original data and tables. We convert the site's frame data and some of its manually assigned labels into move timings for the model. The project's MIT license excludes those data and labels. The [site's terms](https://er-frame-data.nyasu.business/tos) prohibit commercial use and marketing analysis. The [upstream data project](https://github.com/sovietspaceship/elden-ring-frame-data-explorer-data) documents the sources. This is an independent player research project with no endorsement from the game's publisher or developers.

Thanks to 游侠并非骑士 for Part 1 of *Cleanrot Knight's Sword vs. Cleanrot Knight's Sword* (《尊腐骑士刺剑 VS 尊腐骑士刺剑》), which helped us study how skilled players close distance and back away.

Thanks to the maintainers and contributors of [ER - Motion Values and Attack Data](https://docs.google.com/spreadsheets/d/1j4bpTbsnp5Xsgw9TP2xv6d8R4qk0ErpE9r_5LGIDraU/edit?gid=419422255#gid=419422255). We used the spreadsheet to calibrate PvP poise damage for the Cleanrot Knight's Sword and Flame Spear in the single-PC prototype.

The original source code and documentation use the [MIT License](LICENSE). The weights of both models are covered separately by the [noncommercial license](deployment/phase3_runner/MODEL_LICENSE.md). See the [source notices](NOTICE.md) for the game, third-party components and data sources.

**Data review.** From the source root, run `python research/session_review.py player.zip --out review` with a new output folder. A single `.jsonl.gz` segment works too. Each segment produces samples and a report with timestamps, states, HP changes and gaps. Missing terminal evidence leaves the result unknown. Inputs indicate intent. Check animations for executed moves. Use these samples for offline imitation and evaluation, never as fresh PPO rollouts.
