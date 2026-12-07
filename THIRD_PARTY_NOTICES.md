# 第三方组件

清影修复的界面和流程代码与下面这些组件分开授权。

## CodeFormer

- 项目：https://github.com/sczhou/CodeFormer
- 许可：S-Lab License 1.0
- 默认允许非商用的使用和再分发，并要求保留版权声明。
- 商用再分发需要联系贡献者。官方仓库给出的联系邮箱是 shangchenzhou@gmail.com。
- 本程序不附带 CodeFormer 源码和权重。用户或安装程序在获得相应权利后再放到本机。

## Real-ESRGAN

- 项目：https://github.com/xinntao/Real-ESRGAN
- 代码许可：BSD 3-Clause，Copyright (c) 2021 Xintao Wang
- 再分发代码或权重时保留该版权声明和许可文本，且不用作者名义为产品背书。
- 放大使用的文件名是官方发布的 `RealESRGAN_x2plus.pth`。

## FFmpeg

- 清理、拆帧、抽音轨和合成通过命令行调用 FFmpeg，没有把它编译进本程序。
- 去隔行优先用 `bwdif`（一帧还是一帧），去噪用 `hqdn3d`，去方块用 `deblock`。
- 随产品分发 FFmpeg 时，使用你选定的那一份构建，并附上它自己的许可证。

## 人脸检测

修脸时通过 CodeFormer 自带的 facelib 调用 RetinaFace。检测权重由该库在第一次运行时下载。售卖安装包前把这项也放进许可核对。
