"""Generate an original, silent screen recording and a separate timed transcript."""

import os
from pathlib import Path

import av
from PIL import Image, ImageDraw, ImageFont

# The displayed text never enters the index directly. Captions supply a second channel.
LESSONS = [
    (
        "TCP 三次握手",
        "SYN     SYN + ACK     ACK",
        "客户端发起连接，双方确认初始序列号后才能传输数据。",
    ),
    (
        "TCP 四次挥手",
        "FIN     ACK     FIN     ACK",
        "结束连接时两个方向分别关闭，主动方还要等待一段时间。",
    ),
    (
        "指数退避",
        "重试间隔     1s     2s     4s",
        "请求失败后逐渐延长等待时间，避免大量客户端一起重试。",
    ),
    (
        "滑动窗口",
        "接收方通告可用缓冲区",
        "发送端根据对端剩余空间调整在途数据量，防止收不下。",
    ),
    (
        "缓存穿透",
        "布隆过滤器拦截无效键",
        "查询的商品根本不存在，每次都绕过缓存访问数据库。",
    ),
    (
        "缓存击穿",
        "互斥锁保护热点数据",
        "一个爆款商品的缓存过期，大量请求同时重建同一条记录。",
    ),
    (
        "缓存雪崩",
        "随机打散过期时间",
        "一批不同商品的缓存同时失效，数据库压力突然增大。",
    ),
    ("订单幂等", "唯一请求号与唯一索引", "用户连续点击两次付款，只能创建一笔订单。"),
    (
        "读写分离",
        "主库写入     从库查询",
        "刚刚保存的信息在副本里可能还查不到，因为同步有延迟。",
    ),
    ("消息队列", "异步消费与削峰", "秒杀时先把下单请求排队，后台按处理能力逐步执行。"),
    (
        "事务回滚",
        "库存与余额保持一致",
        "扣款之后如果扣减库存失败，之前的修改需要一起撤销。",
    ),
    (
        "死信队列",
        "超过重试次数后隔离",
        "无法处理的消息单独保存，等待人工排查和重新投递。",
    ),
]
DURATION = 6


def generate(dest: Path):
    dest.mkdir(exist_ok=True, parents=True)
    font = os.getenv("CJK_FONT") or next(
        (
            p
            for p in [
                "C:/Windows/Fonts/msyh.ttc",
                "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                "/System/Library/Fonts/PingFang.ttc",
            ]
            if Path(p).exists()
        ),
        None,
    )
    if not font:
        raise SystemExit("Set CJK_FONT to a Chinese TrueType font")

    def stamp(s):
        return f"00:{s // 60:02}:{s % 60:02},000"

    captions = []
    with av.open(str(dest / "course.mp4"), "w") as movie:
        track = movie.add_stream("libx264", rate=4)
        track.width, track.height, track.pix_fmt = 960, 540, "yuv420p"
        track.options = {"crf": "17", "preset": "veryfast", "g": "12"}
        for i, (title, sub, spoken) in enumerate(LESSONS):
            start = i * DURATION
            captions.append(
                f"{i + 1}\n{stamp(start)} --> {stamp(start + DURATION)}\n{spoken}\n"
            )
            sheet = Image.new("RGB", (960, 540), "#f4f7f1")
            d = ImageDraw.Draw(sheet)

            def label(x, y, s, size, c):
                d.text((x, y), s, font=ImageFont.truetype(font, size), fill=c)

            label(55, 42, "SYSTEMS     /     系统设计笔记", 24, "#156d62")
            label(812, 42, f"{i + 1:02} / 12", 23, "#156d62")
            d.line((55, 100, 905, 100), fill="#aac9bc", width=2)
            label(55, 156, title, 62, "#142e35")
            label(55, 274, sub, 40, "#125549")
            for k in range(8):
                x = 56 + k * 108
                d.rounded_rectangle(
                    (x, 420, x + 89, 445),
                    6,
                    fill="#0a8275" if k < (i % 7) + 1 else "#d7e4dd",
                )
            for j in range(4 * DURATION):
                frame = sheet.copy()
                ImageDraw.Draw(frame).rectangle(
                    (0, 528, 960 * (j + 1) / (4 * DURATION), 539), fill="#eb9942"
                )
                for packet in track.encode(av.VideoFrame.from_image(frame)):
                    movie.mux(packet)
        for packet in track.encode():
            movie.mux(packet)
    (dest / "course.srt").write_text("\n".join(captions), encoding="utf-8")


if __name__ == "__main__":
    generate(Path(__file__).parent / "sample")
