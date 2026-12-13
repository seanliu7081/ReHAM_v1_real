# ReHAM_v1_real

单臂松灵 PiPER-X、官方平行夹爪和三台 RealSense D455 的静态桌面抓放项目。

**当前为 M1 开发版。** 可运行离线会话、枚举相机、采集三路原始 RGB-D。入口没有机械臂使能、运动、CAN 读写或在线模型命令。现场先做三机采集，六轴适配和时空配准将在 M2、M3 继续。

## 真机电脑先采一组数据

在项目独立的 Python 3.10+ 环境中执行。Python 和 PyTorch 的具体版本按现场需要选择。相机入口只需 NumPy 和 pyrealsense2，无需 PyTorch、SAM 权重、CAN 或模型密钥。

```bash
git clone https://github.com/seanliu7081/ReHAM_v1_real.git
cd ReHAM_v1_real
python -m pip install -e '.[cameras]'
python run.py cameras
cp -n configs/cameras.example.json configs/cameras.local.json
```

按相机实际安装位置，把输出中的三个序列号分别填入 `configs/cameras.local.json` 的 `external_left`、`external_right` 和 `wrist`。使用字符串保留前导零。配置模板不按 USB 枚举顺序猜测视角。首次只录 15 组。

```bash
python run.py record --config configs/cameras.local.json --frames 15 --output runs/first_capture
```

| 角色 | RGB8 | 原生 Z16 | 帧率 |
| --- | --- | --- | --- |
| external_left、external_right | 1280×800 | 1280×720 | 15 fps |
| wrist | 640×360 | 640×360 | 15 fps |

表中是请求配置。以设备实际支持的流组合为准。启动失败时检查报错中的相机角色、配置、序列号、USB 连接与设备访问权限。每次录制使用新目录，省略 `--output` 会自动生成目录名。

录包包含以下文件。

- `manifest.json` 记录各相机实际流、标定内参、深度到彩色的外参和米制深度比例。
- `frames.jsonl` 按视角记录文件、各流设备帧号、设备时间戳、时钟域和主机收到帧组的单调时间。
- `<role>/000000.npz` 等文件含 `rgb` 和 `z16` 数组。原始深度保留无效值 0。几何计算前需按每台相机的比例转为米，将无效深度标为 NaN。
- `complete.json` 仅在所有相机完成指定数量采集后生成。未完成的目录可留作排障。

**三个相同序号的文件只表示采集轮次。** 此时没有完成跨相机曝光同步、RGB-D 配准、手眼标定或机械臂状态关联。采集结果不能直接用于运动规划。相机序列号配置与录包默认排除在 Git 之外。

## 离线示例

```bash
python -m pip install -e '.[offline]'
python run.py smoke
```

离线入口使用项目内的 `ReHAMSession`、`FrozenReplies`、`StepCommitGate` 与 `StepLedger`，用合成三视图执行一次 `wait 1` 后结束。腕部深度全部缺失。查看终端 JSON 和 `runs/smoke_*/step_receipts.jsonl` 中的模拟回执。

首轮 CPU 运行结果为 `finished`，执行 1 步，回放 2 条固定回复，设备写入 0 次，在线模型调用 0 次。仅此测试使用原有七轴加双指的合成状态格式。当前结果只验证会话、等待和回执路径，不代表 PiPER-X 六轴运动或抓放已经验证。

## 后续工作

- M2 在真机电脑离线接入六轴模型、实测夹爪开度及 TRACE 轨迹检查。
- M3 用实际录包验证视角、时钟、标定及场景覆盖。M2 与 M3 可并行。
- M4 完成现场停止能力验证后再引入机械臂控制。首个任务为指定方块入浅盘。

详见 [实施计划](ReHAM_v1_real_PLAN.md)。[源码清单](docs/SOURCE.json) 记录移植前的工作树、文件摘要和本地归档信息。新仓直接包含 ReHAM 共享核心及 TRACE 源码，不要求安装旧仓或模拟器。未打包模型权重、仿真资源或设备凭据。
