# tensor-view-layouts

TVL1 保存原始定宽元素字节与具名仿射视图。同一存储 ID 只编码一次，解码后的视图和切片共享不可变 `Storage`。两个不同 ID 即使字节相同，也各有自己的存储对象。整数、大小端、NaN 载荷和浮点负零均按原始字节处理。实现基于 Python 3.11 标准库。[线格式](FORMAT.md)

## 命令行

```sh
python3 -B -m tensor_view_layouts encode spec.json -o example.tvl
python3 -B -m tensor_view_layouts verify example.tvl
python3 -B -m tensor_view_layouts materialize example.tvl reverse --slice '[[0,2,1]]' -o elements.raw
```

以下清单需要调用目录下的 `elements.bin` 恰有 6 字节，按大端 i16 排列。

```json
{
  "storages": [{"dtype":2,"order":1,"size":6,"path":"elements.bin"}],
  "views": [
    {"name":"forward","storage":0,"offset":0,"shape":[3],"strides":[2]},
    {"name":"reverse","storage":0,"offset":4,"shape":[3],"strides":[-2]}
  ]
}
```

清单与唯一一个原始输入可择一用 `-` 从 stdin 读取，包输入也接受 `-`。stdin 必须在开始读取后 90 秒内结束。文件源要求为稳定的普通文件，读取到末尾时检查 inode、大小及时间戳。调用者应在整次操作期间保持输入字节稳定。清单和切片 JSON 上限为 256 KiB、6 层。失败时退出非零，错误类别和适用的零基字节偏移写入 stderr。

发布使用父目录内的独占暂存文件和非阻塞 `flock`。完整写入后依次同步暂存、原子替换、同步父目录。替换前失败会保留原目标，目录同步失败返回 `publication-unconfirmed`，此时新文件可能已可见。重跑持锁后清理目标对应的私有暂存，再从原输入开始。父目录须由调用者控制，文件系统须支持本地原子 rename、文件和目录 fsync 以及 flock。`.tvl1-` 前缀为组件保留，锁文件留在目录中以供合作进程共享，操作期间应避免外部程序改动锁文件、暂存或目标路径。

## Python 接口

```python
from tensor_view_layouts import Bundle, Decoder, Storage, View, encode

storage = Storage(2, 1, bytes.fromhex('0102fffe1234'))
reverse = View(storage, 4, (3,), (-2,))
packet = encode(Bundle([storage], {'reverse': reverse}))
decoder = Decoder()
decoder.feed(packet[:24])
decoder.feed(packet[24:])
bundle = decoder.finish()  # 传输方确认 EOF 后调用
assert bundle.view('reverse').at([0]) == bytes.fromhex('1234')
assert bundle.view('reverse').slice([(2, -1, -1)]).materialize() == storage.data
```

`encode(bundle, receiver)` 与 `view.materialize(receiver)` 可分块写入二进制接收者。`feed` 支持任意输入切点，只有 `finish` 成功才交付对象。成功或失败后调用 `reset()` 再继续使用该实例。库由调用者管理流的 EOF 和等待期限。坐标必须是非负整数，切片每轴须给出显式 `(start, stop, step)`。正步进端点在 `[0,n]`，负步进端点在 `[-1,n-1]`。`-1` 可作为反向遍历的排他终点。零秩表示一个元素，空轴表示无访问。物化前检查 16 MiB 输出上限。

## 离线验证

```sh
python3 -B -m unittest discover -s tests
python3 -B tools/verify_baseline.py --report-dir /tmp/tvl-report
```

基线复制源码到临时目录，进行编译检查、全量测试和带写入栅栏的进程强杀恢复。每轮两个工作进程同时编码、发布、复读和局部物化，使用固定种子预生成输入。独立 oracle 在计时外比对字节和别名身份。报告末行包含三轮正式吞吐中位数，以及 `wait4` 获取的六个正式工作进程中最大的生命周期 RSS。报告同时保存测试的完整输出和实际平台信息。
