"""Small, linked teaching index. These topic notes are not statutory quotations."""
from dataclasses import dataclass

CIVIL = "https://www.samr.gov.cn/zw/zfxxgk/fdzdgknr/bgt/art/2023/art_60fb3863b7364b759123a42d1df568ca.html"
LABOR = "https://www.samr.gov.cn/zw/zfxxgk/fdzdgknr/bgt/art/2023/art_0abfdd261c03417b949df19d869add8d.html"
OLD = "https://neris.csrc.gov.cn/falvfagui/rdqsHeader/mainbody?navbarId=1&secFutrsLawId=c233ba5b69bc4c49bea01157f463b27e"
INJURY = "https://www.moj.gov.cn/pub/sfbgw/zcjd/201012/t20101224_389943.html"


@dataclass(frozen=True)
class Provision:
    law: str
    number: int
    start: str
    end: str
    url: str
    note: str
    related: tuple[int, ...] = ()
    kind: str = "topic"
    headings: tuple[str, ...] = ()

    @property
    def title(self):
        return f"{self.law}第{self.number}条"

    def document(self):
        return {"node_id": self.title + "@" + self.start, "doc_type": "provision",
                "text": self.note, "metadata": {
                    "law": self.law, "article_number": self.number, "title": self.title,
                    "effective_from": self.start, "effective_to": self.end,
                    "source": self.url, "kind": self.kind, "headings": list(self.headings),
                    "paragraphs": self.note.splitlines() if self.kind == "original" else [],
                    "related": [f"{self.law}第{n}条" for n in self.related]}}


def group(law, start, end, url, rows):
    return [Provision(law, n, start, end, url, text, links) for n, text, links in rows]


CATALOG = [
    *group("民法典", "2021-01-01", "", CIVIL, [
        (563, "法定解除合同，核对迟延履行、催告记录和合同目的。", (565, 566)),
        (565, "解除通知的送达及异议，核实通知方式和时间。", (566,)),
        (566, "合同解除后的处理，核对已履行部分、返还和损失。", (577,)),
        (577, "违约责任，核对约定义务、实际履行及损害赔偿请求。", (584, 585)),
        (584, "违约损失范围，核对损失清单、因果关系和可预见性。", (585,)),
        (585, "违约金的约定和调整，核实合同条款及实际损失。", (584,)),
    ]),
    *group("合同法", "1999-10-01", "2021-01-01", OLD, [
        (94, "历史条文。解除合同、催告与迟延履行。", (96, 97)),
        (96, "历史条文。解除通知与异议。", (97,)),
        (97, "历史条文。解除合同后的返还与损失。", (107,)),
        (107, "历史条文。违约责任、履行与损失赔偿。", (113, 114)),
        (113, "历史条文。损失赔偿范围。", (114,)),
        (114, "历史条文。违约金与调整。", (113,)),
    ]),
    *group("劳动合同法", "2013-07-01", "", LABOR, [
        (10, "建立劳动关系、用工时间与书面劳动合同。", (82,)),
        (30, "工资拖欠与劳动报酬支付记录。", (85,)),
        (39, "单位解除劳动合同的事由与证据。", (40, 87)),
        (40, "解除劳动合同的条件、通知和替代安排。", (47, 87)),
        (47, "经济补偿计算，核实工龄与工资口径。", (87,)),
        (82, "未签书面劳动合同与二倍工资，核实签署时间。", (10,)),
        (85, "劳动报酬、加班费及经济补偿的行政处理。", (30,)),
        (87, "违法解除或终止劳动合同的赔偿金。", (47,)),
    ]),
    *group("工伤保险条例", "2011-01-01", "", INJURY, [
        (14, "工伤认定场景，核对时间地点、事故原因和责任材料。", ()),
    ]),
]
# Topic alignment only. The earlier locator is never substituted for a verified citation.
PREDECESSOR = {f"民法典第{n}条": f"合同法第{old}条" for n, old in
               [(563, 94), (565, 96), (566, 97), (577, 107), (584, 113), (585, 114)]}