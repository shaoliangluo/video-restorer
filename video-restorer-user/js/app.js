/**
 * 旧录像清晰化修复工作台前端逻辑 (Vue 3 普通模式，兼容 HBuilderX 直接运行与后端静态托管)
 */
(function () {
  const DEFAULT_API_BASE =
    window.location.port === "8765"
      ? window.location.origin
      : "http://127.0.0.1:8765";

  const App = {
    data() {
      return {
        apiBase: DEFAULT_API_BASE,
        backendOnline: false,
        checkingSystem: false,
        repairingAssets: false,
        sysInfo: {
          gpu_name: "正在检测本机显卡...",
          vram_gb: 0,
          cuda_available: false,
          use_half: false,
          recommended_tile: 128,
          precision_note: "",
          free_disk_gb: 0,
          workspace_drive: "F:",
          ffmpeg_ok: false,
          models_ok: false,
          missing_models: [],
        },

        // 输入与体检状态
        mediaKind: "video",
        videoPath: "",
        outputDir: "",
        probing: false,
        probeError: "",
        probeData: null,

        // 傻瓜式修复参数
        form: {
          fidelity_weight: 0.8,
          output_mode: "1080p_pad",
          fps_mode: "keep",
          target_fps: 25,
          bg_tile: 128,
          face_upsample: false,
          sr_model: "general_x4v3",
          temporal_stabilize: true,
          text_enhance: true,
          deblock: true,
          fill: "off",
          remove_overlay: true,
          overlay_box_text: "",
          resume: true,
        },
        showAdvanced: false,

        // 实时任务监控
        task: null,
        startingTask: false,
        stoppingTask: false,
        cleaningTemp: false,
        cleanMessage: "",
        holdingCompareOriginal: false,
        showLogs: true,
        pollTimer: null,

        // 监控提取（不脑补）
        fz: {
          tab: "faces",
          start: "0:00",
          end: "",
          sensitivity: "standard",
          margin: 0.4,
          per_track: 5,
          max_total: 60,
          multi_frame: true,
          center: "",
          window: 1,
          follow: true,
          method: "mean",
          glare: true,
          frameUrl: "",
          frameW: 0,
          frameH: 0,
          box: null,
          boxText: "",
          drag: null,
        },
        fzJob: null,
        fzTimer: null,
        fzStarting: false,
        fzSelected: null,
        fzPreview: null,
        imgPreviewOpen: false,
      };
    },

    computed: {
      isRunning() {
        return (
          this.task &&
          (this.task.status === "running" || this.task.status === "stopping")
        );
      },

      forensicRunning() {
        return Boolean(
          this.fzJob && (this.fzJob.status === "running" || this.fzJob.status === "stopping")
        );
      },

      systemReady() {
        return (
          this.backendOnline &&
          this.sysInfo.ffmpeg_ok &&
          this.sysInfo.models_ok
        );
      },

      stepIndex() {
        if (!this.task) return 0;
        const st = this.task.stage;
        if (st === "precheck" || st === "extract") return 1;
        if (st === "inference") return 2;
        if (st === "compose") return 3;
        if (st === "completed") return 4;
        return 0;
      },

      etaFormatted() {
        if (!this.task || this.task.eta_seconds == null) return "--";
        const s = Math.max(0, Number(this.task.eta_seconds));
        if (s === 0) return "即将完成";
        const h = Math.floor(s / 3600);
        const m = Math.floor((s % 3600) / 60);
        const sec = s % 60;
        if (h > 0) return `${h}小时${m}分${sec}秒`;
        if (m > 0) return `${m}分${sec}秒`;
        return `${sec}秒`;
      },

      activePreviewSrc() {
        if (!this.task || !this.task.preview_url) return "";
        if (this.holdingCompareOriginal) {
          return `${this.apiBase}/api/task/input_preview?task_id=${encodeURIComponent(
            this.task.task_id
          )}&frame=${this.task.preview_frame || 1}`;
        }
        return `${this.apiBase}${this.task.preview_url}`;
      },
    },

    mounted() {
      this.checkSystem();
      this.tryAttachRunningTask();
      this.tryAttachForensic();
      window.addEventListener("keydown", this.onPreviewKey);
      // 若用户先打开 HBuilderX 页面再启动后端，自动每 4 秒探测重连
      this.reconnectTimer = setInterval(() => {
        if (!this.backendOnline && !this.checkingSystem) {
          this.checkSystem().then(() => {
            if (this.backendOnline) {
              this.tryAttachRunningTask();
            }
          });
        }
      }, 4000);
    },

    beforeUnmount() {
      this.stopPolling();
      this.stopForensicPolling();
      window.removeEventListener("keydown", this.onPreviewKey);
      if (this.reconnectTimer) {
        clearInterval(this.reconnectTimer);
      }
    },

    methods: {
      async apiFetch(path, options = {}) {
        const res = await fetch(`${this.apiBase}${path}`, {
          headers: { "Content-Type": "application/json" },
          ...options,
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
          throw new Error(data.detail || `请求失败 (${res.status})`);
        }
        return data;
      },

      async checkSystem() {
        this.checkingSystem = true;
        try {
          const data = await this.apiFetch("/api/system/check");
          this.sysInfo = data;
          this.backendOnline = true;
          if (!this.probeData && data.recommended_tile) {
            this.form.bg_tile = data.recommended_tile;
          }
        } catch (err) {
          this.backendOnline = false;
        } finally {
          this.checkingSystem = false;
        }
      },

      async repairAssets() {
        this.repairingAssets = true;
        try {
          await this.apiFetch("/api/system/repair_assets", { method: "POST" });
          await this.checkSystem();
          alert("FFmpeg 与全部 4 个模型权重已校验就绪！");
        } catch (err) {
          alert("自动补全失败：" + err.message);
        } finally {
          this.repairingAssets = false;
        }
      },

      setMediaKind(kind) {
        if (this.mediaKind === kind) return;
        // 旧视频和监控提取都用视频，切换时保留已选的录像
        const keepVideo = kind !== "photo" && this.mediaKind !== "photo";
        this.mediaKind = kind;
        if (!keepVideo) {
          this.videoPath = "";
          this.probeData = null;
        }
        this.probeError = "";
      },

      async browsePhoto() {
        if (!this.backendOnline) {
          await this.checkSystem();
          if (!this.backendOnline) {
            alert("后端服务尚未启动，请先运行项目根目录下的 start_server.bat！");
            return;
          }
        }
        try {
          const res = await this.apiFetch("/api/system/select_photo", { method: "POST" });
          if (res.selected && res.path) {
            this.mediaKind = "photo";
            this.videoPath = res.path;
            await this.probeSelectedVideo();
          }
        } catch (err) {
          alert("打开照片选择框失败：" + err.message);
        }
      },

      async browseVideo() {
        if (!this.backendOnline) {
          await this.checkSystem();
          if (!this.backendOnline) {
            alert("后端服务尚未启动，请先运行项目根目录下的 start_server.bat！");
            return;
          }
        }
        try {
          const res = await this.apiFetch("/api/system/select_video", {
            method: "POST",
          });
          if (res.selected && res.path) {
            this.videoPath = res.path;
            await this.probeSelectedVideo();
          }
        } catch (err) {
          alert("打开文件选择框失败：" + err.message);
        }
      },

      async browseOutputFolder() {
        try {
          const res = await this.apiFetch("/api/system/select_folder", {
            method: "POST",
          });
          if (res.selected && res.path) {
            this.outputDir = res.path;
          }
        } catch (err) {
          alert("打开目录选择框失败：" + err.message);
        }
      },

      async probeSelectedVideo() {
        const cleaned = (this.videoPath || "").trim().replace(/^["']|["']$/g, "");
        if (!cleaned) return;
        this.videoPath = cleaned;
        this.probing = true;
        this.probeError = "";
        this.cleanMessage = "";

        try {
          const info = await this.apiFetch("/api/video/probe", {
            method: "POST",
            body: JSON.stringify({ video_path: cleaned }),
          });
          if (this.mediaKind === "forensic" && info.media_kind === "photo") {
            this.probeData = null;
            this.probeError = "监控提取只支持视频。照片请切换到「旧照片」。";
            return;
          }
          this.probeData = info;
          if (this.mediaKind !== "forensic" && (info.media_kind === "photo" || info.media_kind === "video")) {
            this.mediaKind = info.media_kind;
          }

          // 自动填充傻瓜推荐参数
          this.outputDir = info.recommend.output_dir;
          this.form.fidelity_weight = info.recommend.fidelity_weight;
          this.form.output_mode = info.recommend.output_mode;
          this.form.fps_mode = info.recommend.fps_mode;
          this.form.target_fps = info.recommend.target_fps;
          this.form.bg_tile = info.recommend.bg_tile;
          this.form.deblock = info.recommend.deblock !== false;

          // 若存在未完成历史断点，默认勾选断点续跑并同步历史状态预览
          if (info.existing_task) {
            this.form.resume = true;
            this.outputDir = info.existing_task.output_dir || this.outputDir;
            this.form.fidelity_weight = info.existing_task.fidelity_weight;
            this.form.output_mode = info.existing_task.output_mode;
            this.fetchTaskStatusOnce(info.existing_task.task_id);
          } else {
            this.form.resume = true;
          }
        } catch (err) {
          this.probeData = null;
          this.probeError = err.message;
        } finally {
          this.probing = false;
        }
      },

      async tryAttachRunningTask() {
        try {
          const st = await this.apiFetch("/api/task/status");
          if (st && st.task_id) {
            this.task = st;
            this.videoPath = st.video_path || this.videoPath;
            this.outputDir = st.output_dir || this.outputDir;
            if (this.videoPath && !this.probeData) {
              this.probeSelectedVideo();
            }
            if (st.status === "running" || st.status === "stopping") {
              this.startPolling(st.task_id);
            }
          }
        } catch (_) {
          // 当前无运行中任务，静默忽略
        }
      },

      async fetchTaskStatusOnce(taskId) {
        try {
          const st = await this.apiFetch(
            `/api/task/status?task_id=${encodeURIComponent(taskId)}`
          );
          this.task = st;
          this.scrollLogsToBottom();
        } catch (_) {}
      },

      async startTask() {
        if (!this.videoPath.trim()) {
          alert(this.mediaKind === "photo" ? "请先选择或粘贴待修复的照片路径！" : "请先选择或粘贴待修复的旧录像路径！");
          return;
        }
        this.startingTask = true;
        this.cleanMessage = "";
        try {
          const payload = {
            video_path: this.videoPath.trim(),
            output_dir: this.outputDir.trim() || null,
            fidelity_weight: Number(this.form.fidelity_weight),
            fps_mode: this.form.fps_mode,
            target_fps:
              this.form.fps_mode === "custom"
                ? Number(this.form.target_fps)
                : null,
            output_mode: this.form.output_mode,
            bg_tile: Number(this.form.bg_tile),
            face_upsample: Boolean(this.form.face_upsample),
            sr_model: this.form.sr_model,
            temporal_stabilize: Boolean(this.form.temporal_stabilize),
            text_enhance: Boolean(this.form.text_enhance),
            deblock: Boolean(this.form.deblock),
            fill: this.form.fill || "off",
            remove_overlay: Boolean(this.form.remove_overlay),
            overlay_box: (() => {
              const p = String(this.form.overlay_box_text || "")
                .split(/[,，\s]+/)
                .filter(Boolean)
                .map(Number);
              return p.length === 4 && p.every((v) => Number.isFinite(v)) ? p : null;
            })(),
            resume: Boolean(this.form.resume),
          };
          const st = await this.apiFetch("/api/task/start", {
            method: "POST",
            body: JSON.stringify(payload),
          });
          this.task = st;
          this.startPolling(st.task_id);
        } catch (err) {
          alert("启动修复任务失败：" + err.message);
        } finally {
          this.startingTask = false;
        }
      },

      async stopTask() {
        if (!this.task || !this.task.task_id) return;
        this.stoppingTask = true;
        try {
          const st = await this.apiFetch("/api/task/stop", {
            method: "POST",
            body: JSON.stringify({ task_id: this.task.task_id }),
          });
          this.task = st;
        } catch (err) {
          alert("停止任务失败：" + err.message);
        } finally {
          this.stoppingTask = false;
        }
      },

      startPolling(taskId) {
        this.stopPolling();
        this.pollTimer = setInterval(async () => {
          try {
            const st = await this.apiFetch(
              `/api/task/status?task_id=${encodeURIComponent(taskId)}`
            );
            this.task = st;
            this.scrollLogsToBottom();
            if (
              st.status === "completed" ||
              st.status === "failed" ||
              st.status === "stopped"
            ) {
              this.stopPolling();
              if (this.videoPath) {
                // 刷新断点信息
                this.apiFetch("/api/video/probe", {
                  method: "POST",
                  body: JSON.stringify({ video_path: this.videoPath }),
                })
                  .then((info) => {
                    this.probeData = info;
                  })
                  .catch(() => {});
              }
            }
          } catch (_) {}
        }, 1000);
      },

      stopPolling() {
        if (this.pollTimer) {
          clearInterval(this.pollTimer);
          this.pollTimer = null;
        }
      },

      scrollLogsToBottom() {
        this.$nextTick(() => {
          const el = this.$refs.logContainer;
          if (el) {
            el.scrollTop = el.scrollHeight;
          }
        });
      },

      async openFolder(targetPath) {
        const p = targetPath || this.outputDir;
        if (!p) return;
        try {
          await this.apiFetch("/api/system/open_folder", {
            method: "POST",
            body: JSON.stringify({ path: p }),
          });
        } catch (err) {
          alert("打开文件夹失败：" + err.message);
        }
      },

      async cleanTempFrames() {
        if (!this.task || !this.task.task_id) return;
        if (
          !confirm(
            "确定清理中间拆帧与修复序列帧吗？\n（最终生成的 MP4 成片会完整保留，清理后可大幅释放磁盘空间）"
          )
        ) {
          return;
        }
        this.cleaningTemp = true;
        try {
          const res = await this.apiFetch("/api/task/clean_temp", {
            method: "POST",
            body: JSON.stringify({ task_id: this.task.task_id }),
          });
          this.cleanMessage = `已成功清理临时序列帧，释放 ${res.freed_mb} MB 磁盘空间！`;
          await this.checkSystem();
        } catch (err) {
          alert("清理失败：" + err.message);
        } finally {
          this.cleaningTemp = false;
        }
      },

      // ------------------------------------------------------------ 监控提取（不脑补）
      formatSeconds(s) {
        const v = Math.max(0, Number(s) || 0);
        const m = Math.floor(v / 60);
        const sec = v % 60;
        return m > 0 ? `${m}分${sec}秒` : `${sec}秒`;
      },

      boxStyle(box, w, h) {
        if (!box || !w || !h) return {};
        return {
          left: (box[0] / w) * 100 + "%",
          top: (box[1] / h) * 100 + "%",
          width: ((box[2] - box[0]) / w) * 100 + "%",
          height: ((box[3] - box[1]) / h) * 100 + "%",
        };
      },

      loadRegionFrame() {
        if (!this.videoPath.trim()) {
          alert("请先选择监控录像。");
          return;
        }
        const t = (this.fz.center || "0").trim();
        this.fz.box = null;
        this.fz.boxText = "";
        this.fz.frameW = 0;
        this.fz.frameH = 0;
        this.fz.frameUrl = `${this.apiBase}/api/forensic/frame?video_path=${encodeURIComponent(
          this.videoPath.trim()
        )}&t=${encodeURIComponent(t)}&_=${Date.now()}`;
      },

      onRegionImgLoad(e) {
        this.fz.frameW = e.target.naturalWidth;
        this.fz.frameH = e.target.naturalHeight;
      },

      regionPoint(e) {
        const img = this.$refs.regionImg;
        if (!img || !this.fz.frameW) return null;
        const rect = img.getBoundingClientRect();
        const x = ((e.clientX - rect.left) / rect.width) * this.fz.frameW;
        const y = ((e.clientY - rect.top) / rect.height) * this.fz.frameH;
        return [
          Math.round(Math.min(this.fz.frameW, Math.max(0, x))),
          Math.round(Math.min(this.fz.frameH, Math.max(0, y))),
        ];
      },

      onRegionDown(e) {
        if (this.forensicRunning) return;
        const p = this.regionPoint(e);
        if (!p) return;
        this.fz.drag = p;
        this.fz.box = [p[0], p[1], p[0], p[1]];
      },

      onRegionMove(e) {
        if (!this.fz.drag) return;
        const p = this.regionPoint(e);
        if (!p) return;
        const d = this.fz.drag;
        this.fz.box = [Math.min(d[0], p[0]), Math.min(d[1], p[1]), Math.max(d[0], p[0]), Math.max(d[1], p[1])];
      },

      onRegionUp() {
        if (!this.fz.drag) return;
        this.fz.drag = null;
        const b = this.fz.box;
        if (!b || b[2] - b[0] < 4 || b[3] - b[1] < 4) {
          this.fz.box = null;
          this.fz.boxText = "";
          return;
        }
        this.fz.boxText = b.join(",");
      },

      applyBoxText() {
        const p = String(this.fz.boxText || "")
          .split(/[,，\s]+/)
          .filter(Boolean)
          .map(Number);
        if (p.length === 4 && p.every((v) => Number.isFinite(v))) {
          this.fz.box = [Math.min(p[0], p[2]), Math.min(p[1], p[3]), Math.max(p[0], p[2]), Math.max(p[1], p[3])];
        }
      },

      openPreview(r) {
        this.fzPreview = r;
      },

      closePreview() {
        this.fzPreview = null;
      },

      previewIndex() {
        const list = (this.fzJob && this.fzJob.results) || [];
        return this.fzPreview ? list.findIndex((x) => x.rank === this.fzPreview.rank) : -1;
      },

      stepPreview(delta) {
        const list = (this.fzJob && this.fzJob.results) || [];
        const next = list[this.previewIndex() + delta];
        if (next) this.fzPreview = next;
      },

      onPreviewKey(e) {
        if (this.imgPreviewOpen && e.key === "Escape") {
          this.imgPreviewOpen = false;
          return;
        }
        if (!this.fzPreview) return;
        if (e.key === "Escape") this.closePreview();
        else if (e.key === "ArrowLeft") this.stepPreview(-1);
        else if (e.key === "ArrowRight") this.stepPreview(1);
      },

      async startForensicFaces() {
        this.fzStarting = true;
        this.fzSelected = null;
        this.fzPreview = null;
        try {
          const job = await this.apiFetch("/api/forensic/faces/start", {
            method: "POST",
            body: JSON.stringify({
              video_path: this.videoPath.trim(),
              output_dir: this.outputDir.trim() || null,
              start: String(this.fz.start || "0"),
              end: String(this.fz.end || ""),
              sensitivity: this.fz.sensitivity,
              margin: Number(this.fz.margin),
              per_track: Number(this.fz.per_track),
              max_total: Number(this.fz.max_total),
              multi_frame: Boolean(this.fz.multi_frame),
            }),
          });
          this.fzJob = job;
          this.startForensicPolling(job.job_id);
        } catch (err) {
          alert("启动人脸提取失败：" + err.message);
        } finally {
          this.fzStarting = false;
        }
      },

      async startForensicRegion() {
        if (!this.fz.box) {
          alert("请先在画面上框出要叠加的区域。");
          return;
        }
        this.fzStarting = true;
        try {
          const job = await this.apiFetch("/api/forensic/region/start", {
            method: "POST",
            body: JSON.stringify({
              video_path: this.videoPath.trim(),
              output_dir: this.outputDir.trim() || null,
              center: String(this.fz.center || "0"),
              box: this.fz.box,
              before: Number(this.fz.window),
              after: Number(this.fz.window),
              follow: Boolean(this.fz.follow),
              method: this.fz.method,
              glare: Boolean(this.fz.glare),
            }),
          });
          this.fzJob = job;
          this.startForensicPolling(job.job_id);
        } catch (err) {
          alert("启动区域叠加失败：" + err.message);
        } finally {
          this.fzStarting = false;
        }
      },

      async stopForensic() {
        if (!this.fzJob) return;
        try {
          this.fzJob = await this.apiFetch("/api/forensic/stop", {
            method: "POST",
            body: JSON.stringify({ job_id: this.fzJob.job_id }),
          });
        } catch (err) {
          alert("停止失败：" + err.message);
        }
      },

      startForensicPolling(jobId) {
        this.stopForensicPolling();
        this.fzTimer = setInterval(async () => {
          try {
            const st = await this.apiFetch(`/api/forensic/status?job_id=${encodeURIComponent(jobId)}`);
            this.fzJob = st;
            this.$nextTick(() => {
              const el = this.$refs.fzLogContainer;
              if (el) el.scrollTop = el.scrollHeight;
            });
            if (st.status !== "running" && st.status !== "stopping") {
              this.stopForensicPolling();
              if (st.kind === "faces" && st.results && st.results.length && !this.fzSelected) {
                this.fzSelected = st.results[0];
              }
            }
          } catch (_) {}
        }, 1000);
      },

      stopForensicPolling() {
        if (this.fzTimer) {
          clearInterval(this.fzTimer);
          this.fzTimer = null;
        }
      },

      async tryAttachForensic() {
        try {
          const st = await this.apiFetch("/api/forensic/status");
          if (st && st.job_id) {
            this.fzJob = st;
            if (st.status === "running" || st.status === "stopping") {
              this.mediaKind = "forensic";
              this.videoPath = st.video_path || this.videoPath;
              this.fz.tab = st.kind === "region" ? "region" : "faces";
              this.startForensicPolling(st.job_id);
            }
          }
        } catch (_) {}
      },
    },
  };

  Vue.createApp(App).mount("#app");
})();
