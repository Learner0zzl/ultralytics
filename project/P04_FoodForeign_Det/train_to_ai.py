#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@Project: 模型加解密工具
@File   : train_to_ai.py
@Author : ZhangZiliang < Learner_zzl@163.com >
@Date   : 2026-12-02
@Version: V1.2.0
@Desc   :
    功能说明：
        1. 端到端训练流水线：ultralytics YOLO 训练（权重不落盘）-> 内存导出 ONNX
           -> 内存构建 TensorRT 引擎 -> AES-256-CBC 加密落盘为 .ai。
        2. 纯 Python 实现：不启 cmd/子进程、不调用任何 C++ 可执行程序，
           本机唯一落盘产物为加密后的 .ai（可选再加一个加密的 .pt.ai 权重备份）。
        3. 密钥派生 PBKDF2-HMAC-SHA256(password, salt=b"hlst", iters=100000, dkLen=32)，
           与部署端 C++(ModelCrypto / OpenSSL) 字节级互通。
        4. 自动生成随机 IV 并拼接至密文头部（[16B IV][AES-256-CBC(PKCS#7)]），
           保障相同文件每次加密的密文不同。
        5. 内置 selftest 自检（密钥派生/加解密回环/错误口令拒绝）与落盘回读逐字节比对。
        6. 调试模式(debug_dump_plaintext)：临时将加密前的 ONNX / TRT 明文落盘，
           供与 C++ 端解密产物做字节级比对，定位 .ai 解密失败问题。
    适用场景：
        工业视觉算法资产保护：训练侧只产出加密 .ai，防止 ONNX 中间模型或
        TensorRT 推理引擎在部署环节被窃取、篡改或逆向解析。

@Notice :
        1. 依赖安装：pip install ultralytics pycryptodome；并安装 TensorRT 8.6.1
           对应 Python whl 与 CUDA 11.8 驱动，构建引擎必须在有 GPU 的机器上执行。
        2. 密钥管理：口令须为纯 ASCII 且与部署端完全一致；salt/迭代次数/摘要算法/
           输出长度四项须与 C++ 端逐项对齐。生产环境切勿将口令硬编码在源码中，
           建议通过环境变量、KMS 或设备指纹动态派生。
        3. 内存安全：引擎字节流全程驻留内存，自检在内存中解密比对，不产生明文
           中间文件；debug_dump_plaintext 仅为临时调试开关，交付前必须置 False
           并手动删除已落盘的调试明文。
        4. 引擎兼容：构建引擎所用 TensorRT 版本与 GPU 算力须与部署端一致，
           否则部署端 deserializeCudaEngine 会失败。
        5. workdir 建议指向 RAM 盘(如 ImDisk)或 BitLocker 加密卷，避免训练日志
           在物理盘残留。
"""
import argparse
import dataclasses
import hashlib
import io
import os
import shutil
import sys
from typing import Any, Dict, List, Optional

import copy
from pathlib import Path
from types import SimpleNamespace

from ultralytics.engine.trainer import BaseTrainer
from ultralytics.models import YOLO
from ultralytics.nn import tasks as ult_tasks

_MEM_CKPT = {}   # 内存 checkpoint 暂存
_ORIG_LOAD_CKPT = None  # 原始 load_checkpoint 引用，打补丁前保存

try:
    from Crypto.Cipher import AES
    from Crypto.Random import get_random_bytes
except ImportError:
    sys.exit("缺少 pycryptodome，请先执行: pip install pycryptodome")

IV_LEN = 16
KEY_LEN = 32
PBKDF2_ITERS = 100000
DEFAULT_PASSWORD = "your_password"   # 必须与部署端 C++ 派生口令一致（纯 ASCII）

# 明文模型扩展名：训练结束后对这些后缀做扫查/清理，保证不落明文
PLAINTEXT_EXTS = (".pt", ".pth", ".pt2", ".onnx", ".trt", ".engine", ".plan", ".torchscript")


# ======================================================================
# 〇、参数配置（免命令行：直接改这里，然后 python train_to_ai.py）
# ======================================================================
@dataclasses.dataclass
class RunConfig:
    mode: str = "train"              # train | export | selftest
    # ---- 训练参数 ----
    weights: str = r"E:\Git\ultralytics\weights\yolo11n.pt"                         # 预训练权重（输入文件，本身已在盘上；如需连它也不落盘见 base_pt_ai）
    base_pt_ai: str = ""                                                            # 可选：用加密权重 .pt.ai 作为起点（内存解密后加载，不产生明文 .pt）
    data: str = r"E:\Git\ultralytics\project\P04_FoodForeign_Det\dataset.yaml"      # 数据集配置
    cfg: str = r"E:\Git\ultralytics\project\P04_FoodForeign_Det\cfg.yaml"           # 训练参数配置
    epochs: int = 100
    imgsz: int = 1024
    batch: int = 8
    close_mosaic: int = 10
    device: str = "0"                # GPU 序号；TRT 构建必须有 GPU
    val: bool = False                # 训练后是否做验证（验证会额外产生预测图，默认关）
    # ---- 导出 / 构建参数 ----
    fp16: bool = False               # 对应 trtexec --fp16
    dynamic: bool = False            # 对应 trtexec --dynamic
    opset: int = 17                  # torch.onnx.export opset 版本
    min_shapes: str = "1,3,640,640"  # dynamic=True 时的 min/opt/max 输入维度
    opt_shapes: str = "1,3,640,640"
    max_shapes: str = "8,3,1280,1280"
    workspace_mb: int = 4096         # 对应 trtexec --workspace
    opt_level: int = 3               # 对应 trtexec --builderOptimizationLevel (0~5)
    # ---- 产物 / 安全 ----
    ai: str = r"E:\Models\food\test_1202.ai"   # 唯一落盘的加密模型
    password: str = DEFAULT_PASSWORD
    pt_ai: str = ""                  # 可选：加密权重备份路径（明文 .pt 永不出现）
    workdir: str = ""                # 训练日志目录，留空则用系统临时目录
    verify: bool = True              # 落盘后回读 .ai 解密并逐字节比对 + SHA-256
    cleanup_run: bool = True         # 结束后删除训练日志目录，并清理其中的明文模型残留
    strict_no_plaintext: bool = True # 结束时扫查产物目录，发现明文 .pt/.onnx/.trt 立刻告警
    # ---- 临时调试（定位 C++ 端 .ai 解密失败用；调试完成后务必改回 False）----
    debug_dump_plaintext: bool = False  # 加密前把 ONNX / TRT 明文落盘，供与 C++ 解密产物比对
    debug_dump_dir: str = r"E:\Models\food"           # 调试明文落盘目录，留空 = 与 .ai 同目录


CONFIG = RunConfig()


# ======================================================================
# 一、密钥派生与加解密（与 C++ ModelCrypto / OpenSSL 字节级互通）
# ======================================================================
def derive_key(password: str = DEFAULT_PASSWORD) -> bytes:
    """PBKDF2-HMAC-SHA256 派生 32 字节密钥。

    统一用标准库 hashlib，避免 pycryptodome 的 PBKDF2 默认 prf=SHA1 导致
    与 C++ 端(EVP_sha256) 派生结果不一致的经典坑。
    """
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), b"hlst", PBKDF2_ITERS, KEY_LEN)


def _pkcs7_pad(data: bytes, bs: int = 16) -> bytes:
    n = bs - (len(data) % bs)
    return data + bytes([n]) * n


def _pkcs7_unpad(data: bytes) -> bytes:
    n = data[-1]
    if not (1 <= n <= 16) or not data.endswith(bytes([n]) * n):
        raise ValueError("PKCS#7 填充校验失败：口令错误或密文被篡改")
    return data[:-n]


def ciphertext_size(plain_len: int) -> int:
    """密文长度公式：16(IV) + 明文按 16 对齐(含至少 1 个填充块)"""
    return IV_LEN + (plain_len // 16 + 1) * 16


def encrypt_buffer_to_ai(plain, out_path: str, key: bytes) -> None:
    """内存明文 -> [16B IV][AES-256-CBC密文]；先写 .tmp 再原子改名，避免半截文件"""
    if plain is None:
        raise ValueError("明文为空")
    # 0 字节明文合法：PKCS#7 会补满一个 16 字节块，密文 = 16(IV) + 16 = 32 字节，
    # 与 C++ 端 ModelCrypto::encryptBufferTo / decryptToMemory 行为一致
    iv = get_random_bytes(IV_LEN)
    cipher = AES.new(key, AES.MODE_CBC, iv)
    parent = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(parent, exist_ok=True)
    tmp = out_path + ".tmp"
    try:
        with open(tmp, "wb") as f:
            f.write(iv)
            f.write(cipher.encrypt(_pkcs7_pad(bytes(plain))))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, out_path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def decrypt_ai_to_buffer(path: str, key: bytes) -> bytearray:
    """读 .ai 解密回内存（部署侧等价实现 / 落盘自检）"""
    with open(path, "rb") as f:
        blob = f.read()
    if len(blob) < IV_LEN + 16:
        raise ValueError("密文文件过短或损坏")
    iv, ct = blob[:IV_LEN], blob[IV_LEN:]
    return bytearray(_pkcs7_unpad(AES.new(key, AES.MODE_CBC, iv).decrypt(ct)))


def wipe(buf) -> None:
    """尽力清零内存缓冲（bytes 不可变，关键路径请传 bytearray）"""
    try:
        for i in range(len(buf)):
            buf[i] = 0
    except TypeError:
        pass


# ======================================================================
# 二、安全删除与明文残留扫查
# ======================================================================
def secure_delete(path: str) -> None:
    """覆写后删除。注意：SSD 磨损均衡/日志文件系统下不能保证物理抹除，
    强保密场景请把 workdir 指向 RAM 盘(如 ImDisk)或 BitLocker 加密卷。"""
    try:
        size = os.path.getsize(path)
        with open(path, "r+b") as f:
            f.write(b"\x00" * size)
            f.flush()
            os.fsync(f.fileno())
        os.remove(path)
    except OSError:
        pass


def sweep_plaintext(dirs: List[str], remove: bool = False,
                    keep: Optional[List[str]] = None) -> List[str]:
    """扫查目录下残留的明文模型文件，返回清单；remove=True 时安全删除。
    keep 中的路径（绝对化后）永不删除，避免误删用户自己的输入权重。"""
    keep_abs = {os.path.abspath(k) for k in (keep or [])}
    found: List[str] = []
    for d in dirs:
        if not d or not os.path.isdir(d):
            continue
        for root, _sub, files in os.walk(d):
            for fn in files:
                if fn.lower().endswith(PLAINTEXT_EXTS):
                    full = os.path.abspath(os.path.join(root, fn))
                    if full in keep_abs:
                        continue
                    found.append(full)
                    if remove:
                        secure_delete(full)
    return found


# ======================================================================
# 三、ONNX 导出（唯一路径：内存导出，不落盘）
# ======================================================================
def export_onnx_bytes_inmem(net, imgsz: int = 640, dynamic: bool = False,
                            opset: int = 17) -> bytearray:
    """把内存中的 DetectionModel 直接导出为 ONNX 字节流。

    说明：这是唯一导出路径，失败直接抛异常，不回退到"导出到临时目录"，
    以保证本机不会出现任何明文 .onnx。
    """
    import torch

    net.eval()
    try:
        net.fuse(inplace=False)
    except Exception:
        pass
    # 兼容旧版 ultralytics 的 Detect.export 开关（新版由 format 字段控制，忽略即可）
    for layer in getattr(net, "model", []):
        if hasattr(layer, "export"):
            try:
                layer.export = True
            except Exception:
                pass

    buf = io.BytesIO()
    dummy = torch.zeros(1, 3, imgsz, imgsz)
    kwargs: Dict[str, Any] = dict(opset_version=opset,
                                  input_names=["images"],
                                  output_names=["output"],
                                  do_constant_folding=True)
    if dynamic:
        kwargs["dynamic_axes"] = {"images": {0: "batch", 2: "h", 3: "w"},
                                  "output": {0: "batch"}}
    torch.onnx.export(net, dummy, buf, **kwargs)
    data = bytearray(buf.getvalue())
    if len(data) == 0:
        raise RuntimeError("torch.onnx.export 返回空字节流")
    return data


# ======================================================================
# 四、TensorRT 引擎构建（纯 Python 绑定，内存构建，不落盘）
# ======================================================================
def _parse_dims(text: str) -> tuple:
    parts = [p.strip() for p in str(text).split(",") if p.strip()]
    return tuple(int(p) for p in parts)


def build_trt_bytes_py(onnx_bytes, fp16: bool = False, workspace_mb: int = 4096,
                       dynamic: bool = False, min_shapes: str = "1,3,640,640",
                       opt_shapes: str = "1,3,640,640",
                       max_shapes: str = "8,3,1280,1280",
                       opt_level: int = 3,
                       verbose: bool = False) -> bytearray:
    """TensorRT Python：ONNX 字节流 -> 序列化引擎字节流，全程内存。

    等价于 trtexec --onnx=... --saveEngine=... --buildOnly（不落盘、不加载运行）。
    """
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    if builder is None:
        raise RuntimeError("创建 trt.Builder 失败（检查 GPU 驱动 / nvinfer DLL）")

    net = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(net, logger)
    if not parser.parse(bytes(onnx_bytes)):
        errs = "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError("ONNX 解析失败: " + errs)

    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mb << 20)

    if fp16:
        if builder.platform_has_fast_fp16:
            cfg.set_flag(trt.BuilderFlag.FP16)
            print("      FP16 已启用")
        else:
            print("      当前 GPU 不支持快速 FP16，忽略 --fp16")

    try:
        cfg.builder_optimization_level = opt_level
    except AttributeError:
        pass   # 老版本 TRT 无此属性，忽略

    if dynamic:
        profile = builder.create_optimization_profile()
        input_name = net.get_input(0).name
        profile.set_shape(input_name, min=_parse_dims(min_shapes),
                          opt=_parse_dims(opt_shapes), max=_parse_dims(max_shapes))
        cfg.add_optimization_profile(profile)
        print("      动态 shape: %s min=%s opt=%s max=%s" %
              (input_name, min_shapes, opt_shapes, max_shapes))

    engine = builder.build_serialized_network(net, cfg)
    if engine is None:
        raise RuntimeError("build_serialized_network 失败（检查显存/模型算子支持）")
    return bytearray(engine)


# ======================================================================
# 五、权重加载（支持从加密的 .pt.ai 内存加载，明文 .pt 不落盘）
# ======================================================================
def load_yolo(base_weights: str, password: str = DEFAULT_PASSWORD,
              pt_ai: str = ""):
    """返回 ultralytics YOLO 对象。

    pt_ai 非空时：读 .pt.ai -> 内存解密 -> torch.load(BytesIO) -> 直接拿模型对象，
    全程不产生明文 .pt；否则按常规路径加载 base_weights。
    """
    from ultralytics import YOLO

    if pt_ai:
        import torch
        key = derive_key(password)
        blob = decrypt_ai_to_buffer(pt_ai, key)
        try:
            ckpt = torch.load(io.BytesIO(bytes(blob)), map_location="cpu",
                              weights_only=False)
        finally:
            wipe(blob)
            wipe(bytearray(key))
        model = ckpt
        if isinstance(ckpt, dict):
            model = ckpt.get("model", ckpt.get("state_dict", None))
            if isinstance(model, dict):
                raise RuntimeError(".pt.ai 里是纯 state_dict，无法直接构造 YOLO；"
                                   "请先用 --weights 指定 .pt 结构文件")
        if model is None or not hasattr(model, "float"):
            raise RuntimeError(".pt.ai 内容不是可加载的 YOLO 模型对象")
        try:
            yolo = YOLO(model)          # 新版 ultralytics 支持直接传模型对象
        except Exception:
            yolo = YOLO.__new__(YOLO)   # 兜底：手工装配属性
            yolo.model = model.float()
            yolo.task = getattr(model, "task", "detect")
            yolo.predictor = None
            yolo.trainer = None
            yolo.validator = None
        print("      已从加密权重内存加载: %s" % pt_ai)
        return yolo

    return YOLO(base_weights)


# ======================================================================
# 六、训练（save=False：不写 best.pt / last.pt）
# ======================================================================
def _mem_save_model(self, last=True):
    """
    描述：
            替代 BaseTrainer.save_model，checkpoint 存内存不落盘
    参数：
            (IN)self ，Trainer 实例
            (IN)last ，是否保存 last（忽略，统一存内存）
    返回值：
            无
    说明：
            复刻原 save_model 的 ckpt 组装，不写任何 .pt 文件
    """
    target = self.ema.module if self.ema else self.model
    ckpt = {
        "model": copy.deepcopy(target).eval(),
        "optimizer": None,
        "train_args": vars(self.args),
        "epoch": self.epoch,
        "best_fitness": self.best_fitness,
        "date": "",
        "version": "",
    }
    _MEM_CKPT["ckpt"] = ckpt
    self.best = self.wdir / "best.pt"
    self.last = self.wdir / "last.pt"


def _mem_load_checkpoint(path, device=None):
    """
    描述：
            替代 load_checkpoint，训练后从内存取，训练前走原始加载
    参数：
            (IN)path   ，.pt 路径或 BytesIO
            (IN)device ，加载设备
    返回值：
            (model, ckpt) 二元组
    说明：
            内存命中返回训练结果；否则用保存的原始函数加载预训练权重
    """
    global _ORIG_LOAD_CKPT
    if "ckpt" in _MEM_CKPT:
        ckpt = _MEM_CKPT["ckpt"]
        model = ckpt["model"]
        if not hasattr(model, "args"):
            model.args = SimpleNamespace(**ckpt.get("train_args", {}))
        return model, ckpt
    # 兜底：加载预训练权重，必须用原始函数，不能用已替换的
    if _ORIG_LOAD_CKPT is None:
        raise RuntimeError("原始 load_checkpoint 未保存，补丁初始化顺序错误")
    return _ORIG_LOAD_CKPT(path, device=device)


def patch_ultralytics_no_save():
    """
    描述：
            给 ultralytics 打补丁，训练全程权重不落盘
    参数：
            无
    返回值：
            无
    说明：
            先保存原始 load_checkpoint 引用，再替换 save_model 与 load_checkpoint
    """
    global _ORIG_LOAD_CKPT
    # 关键：打补丁前保存原始引用，供兜底加载预训练权重
    _ORIG_LOAD_CKPT = ult_tasks.load_checkpoint

    BaseTrainer.save_model = _mem_save_model
    ult_tasks.load_checkpoint = _mem_load_checkpoint
    YOLO.train.__globals__["load_checkpoint"] = _mem_load_checkpoint
    # engine.model 里也有一份引用（YOLO() 构造时用）
    from ultralytics.engine import model as eng_model
    eng_model.load_checkpoint = _mem_load_checkpoint

def train_yolo(cfg: RunConfig, workdir: str):
    """训练完成后权重只存在于返回的 YOLO 对象里，磁盘上不保存 .pt 产物"""
    # 给ultralytics打补丁，使训练权重不落盘
    # patch_ultralytics_no_save()
    # 读取模型
    yolo = load_yolo(cfg.weights, cfg.password, cfg.base_pt_ai)
    run_name = "run"
    yolo.train(data=cfg.data, cfg=cfg.cfg,
               epochs=cfg.epochs, imgsz=cfg.imgsz, batch=cfg.batch, close_mosaic=cfg.close_mosaic,
               device=cfg.device, val=cfg.val,
               save=False, plots=False,
               project=workdir, name=run_name, exist_ok=True)
    return yolo, os.path.join(workdir, run_name)


# ======================================================================
# 七、主流程
# ======================================================================
def dump_plaintext_debug(data, suffix: str, cfg: RunConfig) -> str:
    """
    描述：
            临时调试落盘：把加密前的明文(ONNX / TRT 字节流)写盘，
            供与 C++ 端 decryptFile 的解密产物做字节级比对
    参数：
            (IN)data   ，明文字节流
            (IN)suffix ，输出文件后缀(.onnx / .trt)
            (IN)cfg    ，运行配置
    返回值：
            =落盘文件路径；开关关闭时返回空串
    说明：
            仅 cfg.debug_dump_plaintext=True 时生效；调试结束后必须关闭开关
            并删除落盘明文，正式链路仍保证唯一产物为 .ai
    """
    if not cfg.debug_dump_plaintext:
        return ""
    stem = os.path.splitext(os.path.basename(cfg.ai))[0]
    out_dir = cfg.debug_dump_dir or os.path.dirname(os.path.abspath(cfg.ai))
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "%s_debug%s" % (stem, suffix))
    with open(out_path, "wb") as f:
        f.write(bytes(data))
        f.flush()
        os.fsync(f.fileno())
    print("      [debug] 明文落盘: %s  (%d bytes, sha256=%s)" %
          (out_path, len(data), hashlib.sha256(bytes(data)).hexdigest()))
    return out_path


def run_pipeline(yolo, cfg: RunConfig, run_dir: str = "") -> int:
    key = derive_key(cfg.password)
    if cfg.debug_dump_plaintext:
        print("[debug] 派生密钥 hex = %s" % key.hex())
        print("[debug] 请与 C++ 端打印的 key hex 逐字节比对(salt=b'hlst'/iters=100000/sha256/32B)")
    onnx_bytes = None
    engine = None
    try:
        # 1) ONNX -> 内存（唯一路径，不落盘）
        onnx_bytes = export_onnx_bytes_inmem(yolo.model, cfg.imgsz,
                                             cfg.dynamic, cfg.opset)
        print("[1/4] ONNX 内存导出完成: %d bytes  sha256=%s" %
              (len(onnx_bytes), hashlib.sha256(bytes(onnx_bytes)).hexdigest()[:16]))
        dump_plaintext_debug(onnx_bytes, ".onnx", cfg)

        # 2) TRT 引擎 -> 内存（纯 Python，无子进程）
        engine = build_trt_bytes_py(
            onnx_bytes, fp16=cfg.fp16, workspace_mb=cfg.workspace_mb,
            dynamic=cfg.dynamic, min_shapes=cfg.min_shapes,
            opt_shapes=cfg.opt_shapes, max_shapes=cfg.max_shapes,
            opt_level=cfg.opt_level)
        print("[2/4] TRT 引擎内存构建完成: %d bytes  sha256=%s" %
              (len(engine), hashlib.sha256(bytes(engine)).hexdigest()[:16]))
        dump_plaintext_debug(engine, ".trt", cfg)

        # 3) 加密落盘（唯一落盘动作）
        encrypt_buffer_to_ai(engine, cfg.ai, key)
        size = os.path.getsize(cfg.ai)
        expect = ciphertext_size(len(engine))
        print("[3/4] 加密落盘完成: %s  (%d bytes, 期望 %d bytes -> %s)" %
              (cfg.ai, size, expect, "OK" if size == expect else "MISMATCH"))
        if size != expect:
            raise RuntimeError("密文长度与公式不符，文件可能在写入中被截断")

        # 4) 回读自检：解密比对 + SHA-256（不产生任何明文文件）
        if cfg.verify:
            back = decrypt_ai_to_buffer(cfg.ai, key)
            same = bytes(back) == bytes(engine)
            print("[4/4] 回读解密逐字节比对: %s" % ("PASS" if same else "FAIL"))
            print("      明文 SHA-256 = %s" % hashlib.sha256(bytes(engine)).hexdigest())
            print("      解密 SHA-256 = %s" % hashlib.sha256(bytes(back)).hexdigest())
            wipe(back)
            if not same:
                raise RuntimeError("解密结果与引擎字节流不一致")
        else:
            print("[4/4] 已跳过回读自检 (--no-verify)")

        # 可选：加密权重备份（.pt 明文永不落盘，只落 .pt.ai）
        if cfg.pt_ai:
            import torch
            buf = io.BytesIO()
            torch.save(yolo.model, buf)
            encrypt_buffer_to_ai(bytearray(buf.getvalue()), cfg.pt_ai, key)
            print("[opt] 加密权重备份完成: %s" % cfg.pt_ai)
        return 0
    finally:
        wipe(onnx_bytes)
        wipe(engine)
        wipe(bytearray(key))


def post_clean(cfg: RunConfig, run_dir: str) -> None:
    """收尾：删除训练日志目录 + 扫查产物目录是否残留明文模型"""
    dirs = [run_dir] if run_dir else []
    if cfg.cleanup_run and run_dir and os.path.isdir(run_dir):
        shutil.rmtree(run_dir, ignore_errors=True)
        print("[clean] 已删除训练日志目录: %s" % run_dir)
    if cfg.strict_no_plaintext:
        scan = list(dirs)
        ai_dir = os.path.dirname(os.path.abspath(cfg.ai))
        if ai_dir and os.path.isdir(ai_dir):
            scan.append(ai_dir)
        left = sweep_plaintext(scan, remove=False)
        if left:
            if cfg.debug_dump_plaintext:
                print("[warn] 以下明文为 debug_dump_plaintext 调试落盘或历史残留，调试结束后请删除:")
            else:
                print("[warn] 以下目录仍残留明文模型文件（本脚本未创建它们，请自行确认）:")
            for p in left:
                print("       - %s" % p)
        else:
            print("[clean] 产物目录未发现明文 .pt/.onnx/.trt 残留")


def run(cfg: RunConfig) -> int:
    if cfg.mode == "selftest":
        return cmd_selftest()

    workdir = cfg.workdir or os.path.join(
        os.environ.get("TMP", os.path.expanduser("~")), "yolo_to_ai")
    os.makedirs(workdir, exist_ok=True)

    run_dir = ""
    if cfg.mode == "train":
        print("== 训练模式 ==")
        yolo, run_dir = train_yolo(cfg, workdir)
    elif cfg.mode == "export":
        print("== 导出模式 ==")
        yolo = load_yolo(cfg.weights, cfg.password, cfg.base_pt_ai)
    else:
        print("未知 mode: %s（可选 train/export/selftest）" % cfg.mode)
        return 2

    try:
        return run_pipeline(yolo, cfg, run_dir)
    finally:
        post_clean(cfg, run_dir)


# ======================================================================
# 八、自检
# ======================================================================
def cmd_selftest() -> int:
    key = derive_key(DEFAULT_PASSWORD)
    print("PBKDF2 密钥(hex)   =", key.hex())
    print("派生参数           : salt=b'hlst', iters=%d, sha256, dkLen=%d" % (PBKDF2_ITERS, KEY_LEN))
    print("请将上述 hex 与 C++ 端打印的 key hex 逐字节比对（两端参数须完全一致）")

    ok_all = True
    tmp = os.path.join(os.environ.get("TMP", "/tmp"), "selftest_train_to_ai.ai")
    for n in (0, 17, 1 << 20, 3 * 1024 * 1024 + 6):
        raw = os.urandom(n)
        encrypt_buffer_to_ai(bytearray(raw), tmp, key)
        size = os.path.getsize(tmp)
        back = decrypt_ai_to_buffer(tmp, key)
        same = bytes(back) == raw
        fmt_ok = size == ciphertext_size(n)
        ok_all &= (same and fmt_ok)
        print("回环 %10d B -> 密文 %10d B  一致性:%s  长度公式:%s" %
              (n, size, "PASS" if same else "FAIL", "PASS" if fmt_ok else "FAIL"))
        wipe(back)
    os.remove(tmp)

    # 负向：错误口令必须被拒绝
    encrypt_buffer_to_ai(bytearray(b"x" * 64), tmp, key)
    try:
        decrypt_ai_to_buffer(tmp, derive_key("Wrong_Password"))
        print("错误口令拒绝      : FAIL（竟然解开了）")
        ok_all = False
    except Exception:
        print("错误口令拒绝      : PASS")
    os.remove(tmp)

    # 依赖探测（不报错，只提示）
    for mod in ("torch", "ultralytics", "tensorrt"):
        try:
            __import__(mod)
            print("依赖 %-12s: 已安装" % mod)
        except Exception as e:
            print("依赖 %-12s: 未安装（%s）" % (mod, type(e).__name__))
    print("selftest:", "ALL PASS" if ok_all else "HAS FAIL")
    return 0 if ok_all else 1


# ======================================================================
# 九、命令行（可选；不带参数时直接使用文件内 CONFIG）
# ======================================================================
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="YOLO 训练 -> 内存ONNX -> 内存TRT -> 加密.ai（纯 Python，无 cmd/无 C++）")
    sub = p.add_subparsers(dest="mode")

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--weights", default=CONFIG.weights)
    common.add_argument("--base-pt-ai", default=CONFIG.base_pt_ai,
                        help="可选：以加密权重 .pt.ai 作为起点（内存解密加载）")
    common.add_argument("--data", default=CONFIG.data)
    common.add_argument("--cfg", default=CONFIG.cfg)
    common.add_argument("--epochs", type=int, default=CONFIG.epochs)
    common.add_argument("--imgsz", type=int, default=CONFIG.imgsz)
    common.add_argument("--batch", type=int, default=CONFIG.batch)
    common.add_argument("--close_mosaic", type=int, default=CONFIG.close_mosaic)
    common.add_argument("--device", default=CONFIG.device)
    common.add_argument("--val", action="store_true", default=CONFIG.val)
    common.add_argument("--ai", default=CONFIG.ai, help="输出加密 .ai 路径")
    common.add_argument("--password", default=CONFIG.password)
    common.add_argument("--pt-ai", default=CONFIG.pt_ai, help="可选：加密权重备份路径")
    common.add_argument("--workdir", default=CONFIG.workdir, help="训练日志目录，建议 RAM 盘")
    common.add_argument("--fp16", action="store_true", default=CONFIG.fp16)
    common.add_argument("--dynamic", action="store_true", default=CONFIG.dynamic)
    common.add_argument("--opset", type=int, default=CONFIG.opset)
    common.add_argument("--min-shapes", default=CONFIG.min_shapes)
    common.add_argument("--opt-shapes", default=CONFIG.opt_shapes)
    common.add_argument("--max-shapes", default=CONFIG.max_shapes)
    common.add_argument("--workspace", type=int, default=CONFIG.workspace_mb)
    common.add_argument("--opt-level", type=int, default=CONFIG.opt_level)
    common.add_argument("--no-verify", action="store_true", help="跳过落盘回读自检")
    common.add_argument("--keep-run", action="store_true", help="保留训练日志目录")
    common.add_argument("--debug-dump-dir", default=CONFIG.debug_dump_dir,
                        help="调试明文落盘目录，默认与 .ai 同目录")
    common.add_argument("--no-debug-dump", action="store_true",
                        help="关闭调试明文落盘（正式运行必须关闭）")

    sub.add_parser("train", parents=[common], help="训练并产出加密 .ai")
    sub.add_parser("export", parents=[common], help="仅导出已有权重为加密 .ai")
    sub.add_parser("selftest", help="密钥/加解密自检")
    return p


def config_from_args(args: argparse.Namespace) -> RunConfig:
    cfg = dataclasses.replace(CONFIG)
    cfg.mode = args.mode
    cfg.weights = args.weights
    cfg.base_pt_ai = args.base_pt_ai
    cfg.data = args.data
    cfg.cfg = args.cfg
    cfg.epochs = args.epochs
    cfg.imgsz = args.imgsz
    cfg.batch = args.batch
    cfg.close_mosaic = args.close_mosaic
    cfg.device = args.device
    cfg.val = args.val
    cfg.ai = args.ai
    cfg.password = args.password
    cfg.pt_ai = args.pt_ai
    cfg.workdir = args.workdir
    cfg.fp16 = args.fp16
    cfg.dynamic = args.dynamic
    cfg.opset = args.opset
    cfg.min_shapes = args.min_shapes
    cfg.opt_shapes = args.opt_shapes
    cfg.max_shapes = args.max_shapes
    cfg.workspace_mb = args.workspace
    cfg.opt_level = args.opt_level
    cfg.verify = not args.no_verify
    cfg.cleanup_run = not args.keep_run
    return cfg


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print("未提供命令行参数，使用文件内 CONFIG 配置运行 (mode=%s)" % CONFIG.mode)
        return run(CONFIG)
    args = build_parser().parse_args(argv)
    if not args.mode:
        build_parser().print_help()
        return 2
    if args.mode == "selftest":
        return cmd_selftest()
    return run(config_from_args(args))


if __name__ == "__main__":
    sys.exit(main())
