"""已逐图核对的九段补充图注。只匹配指定 PDF 版本，不替换解析原文。"""
from dataclasses import dataclass

from .models import Chunk, Citation, DocType, Document, Subject

SOURCE = "人工补录"
# 按原文件名、文件内容和物理页码绑定，避免给同名的其他教材附上图注。
FIGURES = {
    ("进程管理.pdf", "fa8d81cda2a1d90cecdba55c3499f8e2ed2a3272ef2fc3fb835bce2b7e7cf9f3"): {
        21: ("进程状态转换",
             "图中有新建、就绪、运行、阻塞、退出、就绪挂起和阻塞挂起七种进程状态。新建进程获准后可进入就绪或就绪挂起。就绪进程经分派进入运行，超时返回就绪，等待事件时转为阻塞，释放后退出。就绪和阻塞都可通过挂起进入相应的挂起状态，再通过激活返回。事件发生时，阻塞转为就绪，阻塞挂起转为就绪挂起。图中还用虚线表示运行进程可直接转为就绪挂起。"),
    },
    ("内存管理.pdf", "c11cc1fae6aa635a90ac7a8eadb103ae1409d30ac8e95795974d96cd41b079f2"): {
        19: ("ELF 目标文件布局",
             "图中从偏移量 0 开始，依次列出 ELF 文件头、段头表和各节，底部是节头表。段头表旁的说明指出，目标文件中连续分布的段映射到运行时的地址段。右侧括号把 .init、.text 和 .rodata 划入只读代码段，把 .data 和 .bss 划入可读写数据段。下方另列符号表和调试信息，图中注明这部分不会装载到内存。"),
        24: ("可执行文件到物理内存的映射",
             "图中从左到右依次是可执行文件、虚拟地址空间和物理内存空间。深灰色表示代码段 .text，浅灰色表示数据段 .data。两段在文件中紧邻，映射到虚拟地址空间后中间留有空隙，在物理内存中也分开存放。沿虚线看，代码段下边界从文件中的 0x0010 对应到物理内存的 0x8010，数据段下边界从 0x0101 对应到 0x9101。"),
        34: ("虚拟页的分配映射与缓存映射",
             "图中以虚拟地址空间为中心，向左画出到磁盘空间的分配映射，向右画出到物理地址空间的缓存映射。每页为 4KB。可执行文件的 10KB 代码段对应三个黄色虚拟页，5KB 数据段对应两个蓝色虚拟页。绿色的堆占一页，橙色的栈占两页，分别连到磁盘上的页文件。右侧两条橙色映射箭头指向不相邻的物理页。"),
        37: ("MMU 地址转换",
             "内存管理单元（MMU）接收指令或数据的虚拟地址，用它除以页面大小，取商得到虚拟页号 VPN，取余数得到页内偏移 VPO。根据虚拟页号在页表中找到对应的页表项 PTE，再检查有效位。有效位为 1 时页面命中，将页表项的地址字段与页内偏移相加，得到物理地址。否则触发缺页故障异常处理例程，处理后用原虚拟地址再次访问。"),
        38: ("缺页故障处理",
             "虚拟页 VP 发生缺页故障后，操作系统内核先保护现场。若有空闲物理页，就选取一页作为 PP。若没有，则用页面置换算法选出被占用的物理页 PP，其对应的虚拟页为 VP′。若被换出的页已修改，先将它写回磁盘并更新页表，未修改则跳过这一步。随后把 VP 从磁盘调入 PP，更新页表中的映射和内存分配表 BT，再用原虚拟地址重试访问。"),
        44: ("进程的私有页与共享页",
             "图中左右两侧分别是进程 i 和进程 j 的虚拟内存，中间是物理内存，下方是磁盘空间。实线表示缓存映射。两个进程的虚拟页 VP1 分别映射到物理页 PP2 和 PP7，而进程 i 的 VP3 与进程 j 的 VP2 都映射到 PP5。虚线表示分配映射，分别指向磁盘上两个进程各自的私有代码和数据区，以及共同使用的共享代码和数据区。"),
        51: ("多级页表地址转换",
             "图中把虚拟地址 VA 划分为从 VPN1 到 VPNk 的多段虚拟页号和页内偏移 VPO。第一段页号选中第一级页表中的灰色表项，该表项指向第二级页表，再由第二段页号选中其中的表项。沿箭头逐级查找，最后一级选中的表项给出物理页号 PPN。下方的物理地址 PA 由高位的物理页号和低位的页内偏移 PPO 组成。"),
        81: ("两个进程的共享段表",
             "左侧是进程 P1 和 P2 各自的段表，中间是共享段表，右侧是内存。P1 的第 5 号段和 P2 的第 3 号段都指向共享段表中的 cos 项，P1 的第 2 号段和 P2 的第 4 号段都指向 sin 项。两个共享段表项分别通过主存始址指向内存中的 cos 段和 sin 段。图中还画出 P1 的第 3 号段与 P2 的第 2 号段直接指向同一块共享数据。"),
    },
}


@dataclass
class FigureChunk(Chunk):
    filename: str = ""
    source: str = SOURCE


@dataclass
class FigureCitation(Citation):
    source: str = SOURCE


def from_record(**record) -> Chunk:
    """恢复普通片段和带来源的图注，兼容旧索引与旧资料库。"""
    kind = FigureChunk if record.get("source") == SOURCE else Chunk
    return kind(**record)


def with_captions(doc: Document, file_hash: str, chunks: list[Chunk]) -> list[Chunk]:
    """只补没有正文的指定页。编号追加，保留已有正文片段的 ID。"""
    figures = FIGURES.get((doc.filename, file_hash))
    if not figures or doc.subject != Subject.OS or doc.doc_type == DocType.EXAM:
        return chunks
    result = list(chunks)
    present = {c.page for c in result}
    for page, (title, text) in figures.items():
        if page in present or page > doc.page_count:
            continue
        result.append(FigureChunk(
            chunk_id=f"{doc.doc_id}:{len(result)}", doc_id=doc.doc_id,
            filename=doc.filename, page=page, chapter=title, text=text,
            subject=doc.subject, doc_type=doc.doc_type, year=doc.year,
        ))
    return sorted(result, key=lambda c: c.page)
