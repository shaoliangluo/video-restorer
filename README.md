# 清影修复

先清理，再修脸，最后放大。老视频和旧照片用同一条顺序：隔行纹、雪花和压缩方块如果还在，后面的模型会把它们当成细节一起加强。

界面只给能看懂的选项。帧率、放大倍数和清理强度都带默认推荐，并写明选错会怎样。

## 给国内的朋友

不要把 GitHub 链接当作安装方式。国内访问 GitHub 时通时断，对方经常根本打不开页面。

把整个清影修复文件夹压成压缩包，用微信或网盘发出去。对方解压后双击 `启动清影.bat`，不需要打开 GitHub。

模型也一样。界面里的「下载模型」会先试 `gh-proxy.com`、`ghfast.top`、`ghproxy.net`，最后才试 GitHub。这些镜像都不通时，把模型目录里的 `.pth` 文件用网盘传给对方，放进对方电脑上的同一个模型目录即可。

## 运行界面

```bat
py -3 -m pip install -e .
启动清影.bat
```

也可以：

```bat
set PYTHONPATH=src
py -3 -m qingying
```

需要 FFmpeg（含 `ffmpeg` 和 `ffprobe`）在 PATH 里，或把两个 exe 放到 `tools`。

## 视频怎么处理

1. 读取分辨率、帧率、帧数、音轨、是否隔行。
2. 清理：只有隔行才去隔行，并且合成后帧数不变；再按轻微 / 标准 / 偏强去噪和去方块。
3. 抽出音轨，最后原样接回。
4. 在清理后的原始尺寸上修脸。
5. 需要时再放大。标清默认 2 倍，更高的分辨率默认不放大。
6. 按原片帧率合成。补到 60fps 或放进 1080P 都在这一步，不改已经修好的时间轴。

1080P 是把画面等比放进 1920×1080 并补黑边，不是再做一次 AI 放大。

中途停止后，同一套设置再次开始会跳过已经做好的帧。设置一变，就丢掉半成品重来。

## 旧照片

顶部切换到「旧照片」。没有帧率、音轨和去隔行。清理只用画面本身、不靠相邻帧，所以比视频更轻。可以一次选多张。

## 推理环境

界面用现在的 Python。修脸和放大用另一套 Python 3.10 环境，避免和界面互相拖垮：

```bat
powershell -ExecutionPolicy Bypass -File scripts\setup_infer.ps1
```

脚本会先通过国内镜像获取官方 [CodeFormer](https://github.com/sczhou/CodeFormer)，镜像不通再试 GitHub，然后建立 `venv-infer`。模型在界面里点「下载模型」，文件放在 `%LOCALAPPDATA%\QingYing\models`。下载同样先走国内镜像。

环境变量：

- `QINGYING_PYTHON`：推理用的 python.exe
- `QINGYING_CODEFORMER`：CodeFormer 仓库目录
- `QINGYING_MODELS`：模型目录
- `QINGYING_FFMPEG`：ffmpeg.exe 或其目录

## 售卖前的许可

这套界面、探测、推荐文案和流程代码可以做成你的产品。模型不是同一回事：

- CodeFormer 是 S-Lab License 1.0，默认只允许非商用。把源码或 `codeformer.pth` 放进收费安装包之前，需要作者书面许可。联系方式见官方仓库的 `shangchenzhou@gmail.com`。
- Real-ESRGAN 的代码是 BSD 3-Clause。再分发时保留版权声明，不要用作者名义做宣传。权重文件没有单独的许可文本，售卖前再核对一次官方说明。
- FFmpeg 是被调用的独立程序。若随安装包分发，遵守你使用的那一份构建的许可证。

在许可谈妥之前，不要把 CodeFormer 权重打进安装包。推理引擎是可替换的：`src/qingying/worker.py` 只负责「先修脸，再放大」。
