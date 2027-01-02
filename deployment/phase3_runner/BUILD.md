# Windows 私房代打构建

> 本仓库不附第三方帧表快照。重建时不打包运行帧表，首次载入模型时在本机生成并核对。只有在具备相应使用和分发许可时才可再分发相关资产。

默认省略三份运行帧数据。点「载入模型」在线准备，或者用 `import_frames.cmd` 导入有权使用的同版数据。构建包包含 [V2254 与 V2255 模型非商业使用许可](MODEL_LICENSE.md)。

## 运行端组成

模型使用 CPU 推理，包含核心策略、轻击和跑重读出、重置校准、跳跃、翻滚后转向和防御取消方向分支。固定观测为 8822 维，动作维度为 9、3、16。按版核对清单、归一化和固定种子输出。仅载入 NPZ 数值数组与 JSON 元数据，不在使用端反序列化训练用的 Python 检查点。导出时去掉了来源绝对路径，重新计算非学习的结构指纹，并逐张量核对可学习权重未变。实测校准由原始对战验证后导出摘要，不分发私人原始对局。

## 社区复用运行端

开源代码不带本地档案、原始战斗记录、游戏资源、解释器和二进制模型。先下载对应版本官方 Windows ZIP，校验发布摘要，解压到仓库之外的目录。当前目录为本说明所在的 `deployment/phase3_runner`。下面的例子假定原包提取后的根目录位于 `C:\Games\PVPBOT-Runner`。运行无需安装 CUDA 或全局 Python，不要把自己的 `runs`、账号或配置带入构建。

```powershell
$original = (Resolve-Path "C:\Games\PVPBOT-Runner").Path
& "$original\runtime\python.exe" -B -X utf8 .\rebuild.py $original .\build-my-runner.zip
```

输出 ZIP 用此目录的源代码和配置，按 `release_ids.py` 验证原包提供的模型。默认同时收录 V2254 进攻版和 V2255 保守版，面板默认选择 V2254。只构建一版时，可在命令末尾加 `--only 2254` 或 `--only 2255`。构建器逐项检查权重和共享配置，跳过本机对局、设置与运行帧表。发布时另附 ZIP 摘要，供用户核对完整下载文件。在新目录解压、按说明完成帧表准备后运行 `test.cmd`。源码下的 `panel.py` 是界面入口，`portable_binding.py` 负责模型和动作分支，`pvpbot2/duel_assist.py` 处理接管与释放，`pvpbot2/duel_recording.py` 负责记录。底层依赖保持原始行尾，部分特征和先验对源文件的 SHA-256 有要求。

## 重新制作运行环境

复用 ZIP 是最简单的路径。若希望从依赖本身构建，需要完整的 Windows x64 CPython 3.12.10，包含 Tcl/Tk 和标准库。另建独立虚拟环境，并按 `runtime.json` 固定版本。下列命令还会校验 PyTorch CPU 专用 wheel 的 SHA-256。若上游不再提供这些具体版本，可直接采用对应 Release 的原环境。

```powershell
py -3.12 -m venv .build-env
$py = (Resolve-Path ".build-env\Scripts\python.exe").Path
& $py -m pip download --no-deps --only-binary :all: --index-url https://download.pytorch.org/whl/cpu "torch==2.7.1+cpu" -d .build-wheels
$wheel = (Resolve-Path ".build-wheels\torch-2.7.1+cpu-cp312-cp312-win_amd64.whl").Path
& $py -m pip install --no-deps $wheel
& $py -m pip install --no-deps -r .\runtime-lock.txt
& $py .\portable_runtime.py .build-stage $wheel
```

从已核验的同一发布版取出 `models/` 和 `runtime.json`，保持目录结构放进 `.build-stage/`，再运行 `rebuild.py .build-stage .\build-local.zip`。脚本检查 `runtime.json`，不同平台或不同 Python 构建号需要维护者重新验证。不要把依赖缓存或其他软件的本机安装目录原样打包。

## 维护者从自己的训练产物导出

完整训练树中的导出工具放在本目录。维护者需要另备经授权的本机研究环境及私有对局证据。公开用户使用上面两条复用路径即可。模型数值恢复与训练任务无关。

1. 在研究树中准备各版本的 `runs/analysis/human_restart/vNNNN/`，含 `ready.json`、`components.json`、`checkpoint/{manifest.json,model.zip,calibration48.json}` 和三份动作分支。保留该训练树原版的 `pvpbot2`、`pvpbot`、`configs`、帧数据、校准原始证据及已登记的推理组件。私有机器目录不能作为公开源码的输入。研究环境须使用参与者授权的资料。
2. 用该项目本机 Python 运行 `export_model.py .build-export 2254 2255`。只填本次真实存在的候选。脚本核对身份、源文件和三份动作分支，使用训练树的证据核验流程，导出可读数值元数据和 NPZ 张量。绝对来源路径会被移除，字典结构指纹随之变化，所有可训练参数须与原模型逐一相同。随包的窗口表和后滚条件只保留查表信息与校准摘要。
3. 运行 `build.py .build-stage .build-export 2254 2255`。这一步保留研究代码不动，只对发行副本进行接口适配。Windows 环境按上一节组装到 `.build-stage/runtime/`，版本文件位于同一级。用 `.build-stage/runtime/python.exe -B -X utf8 .build-stage/selftest.py` 核对运行端，再使用 `.build-stage/rebuild.py .build-stage .\build-new.zip` 生成分发包。重新解压测试并扫查个人路径、身份、密钥和本机资料，最终再实机验收失焦、停控、局末松键、录制和动作。
4. 新增版本的结构或策略变化需要同步维护 `export_model.py`、`portable_binding.py`、审计样本和回归测试。更换单一文件名无法替换版本。ZIP 摘要、源检查点摘要和派生数值模型清单摘要用途不同，除模型自身外还需一起验证校准与动作分支。

duel_keys.py 定义两端共用的本机键位设置，由采集器构建脚本复制。runner_keys.py 只在发送与释放时翻译动作。keybindings.json 不进入构建。
