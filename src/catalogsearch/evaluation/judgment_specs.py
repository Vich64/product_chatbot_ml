"""Per-query relevance rubrics for IR qrels and the held-out intent/RAG benchmark.

Edit these rubrics (not the generated CSV/JSON by hand) and re-run
``python -m catalogsearch.evaluation.judgments`` so labels stay reproducible and auditable.

``must`` is a tuple of term groups: a product title must contain at least one term from *each*
group to earn grade 3. See :mod:`catalogsearch.evaluation.judgments` for the full rubric.

Benchmark queries must stay disjoint from ``intent_queries.csv`` / ``hard_intent_queries.csv``
(enforced by ``tests/test_evaluation.py`` and ``dataset_checks``).
"""

from __future__ import annotations

from catalogsearch.evaluation.judgments import JudgmentSpec as S

# Accessory words that should never satisfy a device query.
_ACC = ("case", "cover", "screen protector", "tempered glass", "holder", "stand", "strap", "skin")
# Mislabeled "charger" category items (bare cables, LED/industrial power supplies).
_NOT_CHARGER = ("power supply", "switching", "c to c", "usbc to usbc", "usb c to usb c")
_CHARGER = ("charger", "adapter", "charging", "gan", "wall")
_ANDROID = ("android", "smartphone", "galaxy", "moto", "pixel", "redmi", "xiaomi", "5g", "4g")

# ---------------------------------------------------------------------------
# IR relevance judgments: 40 queries, all 6 target categories, price limits & synonyms
# ---------------------------------------------------------------------------
QRELS_SPECS: tuple[S, ...] = (
    # phone (7)
    S("iphone 15 pro max", "phone", must=(("iphone",), ("15",), ("pro max",)), exclude=_ACC),
    S("samsung galaxy s24", "phone", must=(("galaxy",), ("s24",)), exclude=_ACC),
    S("google pixel phone", "phone", must=(("pixel",),), exclude=_ACC),
    S("cheap android phone under $150", "phone", prefer=_ANDROID, exclude=("iphone", *_ACC),
      max_price=150,
      tags=("price",)),
    S("5g smartphone 256gb", "phone", must=(("5g",), ("256gb", "256 gb")), exclude=_ACC),
    S("xiaomi redmi note", "phone", must=(("redmi",), ("note",)), exclude=_ACC),
    S("mobile phone with big battery", "phone", prefer=("5000mah", "6000mah", "5000 mah",
      "6000 mah", "7000mah"), exclude=_ACC, tags=("synonym",)),
    # laptop (7)
    S("gaming laptop rtx", "laptop", must=(("rtx",),), prefer=("gaming",)),
    S("macbook air", "laptop", must=(("macbook air",),)),
    S("notebook computer 16gb ram", "laptop", must=(("16gb", "16 gb"),), tags=("synonym",)),
    S("chromebook for students", "laptop", must=(("chromebook",),)),
    S("lenovo thinkpad", "laptop", must=(("thinkpad",),)),
    S("laptop under $500", "laptop", max_price=500, tags=("price",)),
    S("2-in-1 touchscreen laptop", "laptop", must=(("2-in-1", "2 in 1", "x360", "flip"),),
      prefer=("touch",)),
    # pc (6)
    S("gaming pc rtx", "pc", must=(("rtx",),), prefer=("gaming",)),
    S("desktop computer intel i7", "pc", must=(("i7", "core i7"),), tags=("synonym",)),
    S("all in one pc", "pc", must=(("all-in-one", "all in one", "aio", "imac"),)),
    S("mini pc intel nuc", "pc", must=(("nuc", "mini pc"),)),
    S("apple imac", "pc", must=(("imac",),)),
    S("gaming desktop under $1000", "pc", prefer=("gaming", "rtx", "gtx"), max_price=1000,
      tags=("price", "synonym")),
    # headphones (7)
    S("wireless noise cancelling headphones", "headphones",
      must=(("wireless", "bluetooth", "tws", "true wireless"), ("noise cancelling", "noise canceling",
            "anc", "noise cancellation", "noise-cancelling"))),
    S("sony wh-1000xm5", "headphones", must=(("sony",), ("wh-1000xm5",))),
    S("apple airpods", "headphones", must=(("airpods",),)),
    S("wireless earbuds", "headphones", must=(("earbuds", "earbud", "tws", "in-ear", "earphones"),
      ("wireless", "bluetooth", "tws"))),
    S("gaming headset", "headphones", must=(("gaming",), ("headset", "headphone", "headphones"))),
    S("jbl bluetooth earphones", "headphones", must=(("jbl",),), tags=("synonym",)),
    S("samsung galaxy buds", "headphones", must=(("galaxy buds", "buds"),)),
    # charger (6)
    S("65w usb-c gan charger", "charger", must=(("65w",), ("gan",)), exclude=_NOT_CHARGER, prefer=("usb-c", "type-c",
      "usb c", "pd")),
    S("wireless charger", "charger", must=(("wireless", "magsafe", "qi"),)),
    S("car charger", "charger", must=(("car",),)),
    S("20w iphone fast charger", "charger", must=(("20w",),), prefer=("iphone", "apple", "pd")),
    S("samsung charger", "charger", must=(("samsung",),)),
    S("100w charger", "charger", must=(("100w",), _CHARGER), exclude=_NOT_CHARGER),
    # power_bank (7)
    S("20000mah power bank 65w", "power_bank", must=(("20000mah", "20000 mah", "20000"),
      ("65w", "100w")), ),
    S("10000mah power bank", "power_bank", must=(("10000mah", "10000 mah", "10000"),)),
    S("magsafe power bank", "power_bank", must=(("magsafe", "magnetic"),)),
    S("laptop power bank", "power_bank", must=(("laptop", "65w", "100w", "140w"),)),
    S("solar power bank", "power_bank", must=(("solar",),)),
    S("wireless power bank", "power_bank", must=(("wireless", "magsafe", "qi"),)),
    S("portable charger battery pack", "power_bank", prefer=("portable",), tags=("synonym",)),
)

# ---------------------------------------------------------------------------
# Held-out benchmark: 40 search + 40 info queries (intent, RAG recall & end-to-end routing)
# Tags: short (<=3 words), conversational, price, typo, comparison, question, no_qmark
# ---------------------------------------------------------------------------
_SEARCH: tuple[S, ...] = (
    S("iphone 15 pro 256gb", "phone", must=(("iphone",), ("15",), ("pro",)), exclude=_ACC),
    S("galaxy s23 ultra", "phone", must=(("galaxy",), ("s23",), ("ultra",)), exclude=_ACC,
      tags=("short",)),
    S("pixel 7 5g", "phone", must=(("pixel",), ("7",)), exclude=_ACC, tags=("short",)),
    S("redmi note 15 pro", "phone", must=(("redmi",), ("note",), ("15",), ("pro",)), exclude=_ACC),
    S("oneplus nord smartphone", "phone", must=(("oneplus",), ("nord",)), exclude=_ACC),
    S("phones under $200", "phone", prefer=_ANDROID + ("iphone",), exclude=_ACC, max_price=200, tags=("price", "short")),
    S("do you sell vivo phones?", "phone", must=(("vivo",),), exclude=_ACC,
      tags=("conversational",)),
    S("samsng galaxy a52", "phone", must=(("galaxy",), ("a52",)), exclude=_ACC, tags=("typo",)),
    S("macbook pro m2", "laptop", must=(("macbook pro",), ("m2",)), tags=("short",)),
    S("asus rog gaming laptop", "laptop", must=(("asus",), ("rog", "tuf", "gaming"))),
    S("hp laptop i5 16gb", "laptop", must=(("hp",), ("i5",), ("16gb", "16 gb"))),
    S("laptops below 400 dollars", "laptop", max_price=400, tags=("price",)),
    S("show me lenovo ideapad", "laptop", must=(("lenovo",), ("ideapad",)),
      tags=("conversational",)),
    S("acer chromebook", "laptop", must=(("acer",), ("chromebook",)), tags=("short",)),
    S("lapotp rtx 2060", "laptop", must=(("rtx 2060",),), tags=("typo",)),
    S("rtx gaming tower", "pc", must=(("rtx",),), prefer=("gaming",)),
    S("desktop pc ryzen 7", "pc", must=(("ryzen 7", "ryzen7"),)),
    S("intel nuc mini computer", "pc", must=(("nuc",),)),
    S("imac 24 inch", "pc", must=(("imac",),), prefer=("24",), tags=("short",)),
    S("pc under 600", "pc", max_price=600, tags=("price", "short")),
    S("sony wireless earbuds", "headphones", must=(("sony",), ("earbuds", "wf-", "true wireless",
      "wf"))),
    S("bose quietcomfort", "headphones", must=(("bose",),), prefer=("quietcomfort",),
      tags=("short",)),
    S("airpods pro second gen", "headphones", must=(("airpods pro",),)),
    S("jbl tune", "headphones", must=(("jbl",), ("tune",)), tags=("short",)),
    S("sennheiser headphones", "headphones", must=(("sennheiser",),), tags=("short",)),
    S("headphones under $30", "headphones", max_price=30, tags=("price",)),
    S("can i get a gaming headset", "headphones", must=(("gaming",),),
      tags=("conversational", "no_qmark")),
    S("anker gan charger", "charger", must=(("anker",),), prefer=("gan",), tags=("short",)),
    S("magsafe charger", "charger", must=(("magsafe",),), tags=("short",)),
    S("usb c charger 30w", "charger", must=(("30w",),), prefer=("usb-c", "type-c", "usb c")),
    S("samsung 25w charger", "charger", must=(("samsung",), ("25w",))),
    S("phone charger below $15", "charger", max_price=15, tags=("price",)),
    S("anker power bank", "power_bank", must=(("anker",),), tags=("short",)),
    S("xiaomi power bank 20k", "power_bank", must=(("xiaomi", "mi"), ("20k", "20000"))),
    S("powerbank less than $25", "power_bank", max_price=25, tags=("price",)),
    S("30000mah powerbank", "power_bank", must=(("30000",),), tags=("short",)),
    S("i need a 10000 mah power bank", "power_bank", must=(("10000",),),
      tags=("conversational", "no_qmark")),
    S("headphnes noise cancelling", "headphones", must=(("noise cancelling", "noise canceling",
      "anc", "noise cancellation"),), tags=("typo",)),
    S("galaxy buds2 pro", "headphones", must=(("buds2", "buds 2"),), tags=("short",)),
    S("poweer bank 20000", "power_bank", must=(("20000",),), tags=("typo", "short")),
)

_INFO: tuple[S, ...] = (
    # phone
    S("which phone has the best camera?", "phone", prefer=("camera", "mp"), exclude=_ACC,
      intent="info", tags=("question",)),
    S("iphone or pixel", "phone", must=(("iphone", "pixel"),), exclude=_ACC, intent="info",
      tags=("comparison", "short", "no_qmark")),
    S("is 128gb enough for a phone", "phone", must=(("128gb", "128 gb"),), exclude=_ACC,
      intent="info", tags=("no_qmark",)),
    S("good budget phone for a student", "phone", prefer=_ANDROID + ("iphone",), exclude=_ACC, max_price=250, intent="info",
      tags=("price", "no_qmark")),
    S("what phone lasts longest on battery?", "phone", prefer=("5000mah", "6000mah", "5000 mah",
      "6000 mah", "7000mah"), exclude=_ACC, intent="info", tags=("question",)),
    S("is a 5g phone worth buying now", "phone", must=(("5g",),), exclude=_ACC, intent="info",
      tags=("no_qmark",)),
    S("120hz screen phones explained", "phone", prefer=("120hz", "120 hz"), exclude=_ACC,
      intent="info", tags=("no_qmark",)),
    # laptop
    S("laptop for 4k video editing", "laptop", must=(("i7", "i9", "ryzen 7", "ryzen 9", "rtx", "m3",
      "m2", "32gb", "16gb"),), intent="info", tags=("no_qmark",)),
    S("macbook or windows laptop for college", "laptop", intent="info",
      tags=("comparison", "no_qmark")),
    S("how much ram does a coding laptop need?", "laptop", must=(("16gb", "16 gb", "32gb"),),
      intent="info", tags=("question",)),
    S("is a chromebook enough for school", "laptop", must=(("chromebook",),), intent="info",
      tags=("no_qmark",)),
    S("what gaming laptop is good under 1500?", "laptop", must=(("gaming", "rtx"),),
      max_price=1500, intent="info", tags=("price", "question")),
    S("what laptop should a graphic designer buy?", "laptop", prefer=("oled", "i7", "rtx",
      "retina", "m3", "m2"), intent="info", tags=("question",)),
    S("ssd vs hdd in laptops", "laptop", must=(("ssd",),), intent="info",
      tags=("comparison", "no_qmark")),
    S("how many hours does a laptop battery last?", "laptop", intent="info", tags=("question",)),
    S("tablet or 2-in-1 laptop for note taking", "laptop", must=(("2-in-1", "2 in 1", "x360",
      "flip"),), intent="info", tags=("comparison", "no_qmark")),
    # pc
    S("gaming pc or console which is better?", "pc", prefer=("gaming", "rtx"), intent="info",
      tags=("comparison", "question")),
    S("what pc specs do i need for streaming?", "pc", must=(("i7", "i9", "ryzen 7", "ryzen 9",
      "rtx"),), intent="info", tags=("question",)),
    S("is an all in one computer worth it", "pc", must=(("all-in-one", "all in one", "aio",
      "imac"),), intent="info", tags=("no_qmark",)),
    S("prebuilt vs custom gaming pc", "pc", prefer=("gaming", "rtx"), intent="info",
      tags=("comparison", "no_qmark")),
    S("why choose a mini pc", "pc", must=(("nuc", "mini pc", "mini"),), intent="info",
      tags=("no_qmark",)),
    # headphones
    S("are wireless earbuds bad for your ears?", "headphones", must=(("earbuds", "earbud",
      "tws"),), intent="info", tags=("question",)),
    S("active noise cancelling vs passive isolation", "headphones", must=(("anc", "noise cancelling",
      "noise canceling", "noise cancellation"),), intent="info", tags=("comparison", "no_qmark")),
    S("which headphones stay in while running?", "headphones", prefer=("sport", "running",
      "ear hook", "earhook", "ipx"), intent="info", tags=("question",)),
    S("airpods vs galaxy buds", "headphones", must=(("airpods", "galaxy buds", "buds"),),
      intent="info", tags=("comparison", "no_qmark")),
    S("are bose headphones worth the price?", "headphones", must=(("bose",),), intent="info",
      tags=("question",)),
    S("what headphones are good for gaming", "headphones", must=(("gaming",),), intent="info",
      tags=("no_qmark",)),
    S("open ear vs in ear headphones comfort", "headphones", must=(("open ear", "open-ear",
      "in-ear", "in ear", "bone conduction"),), intent="info", tags=("comparison", "no_qmark")),
    # charger
    S("how does a gan charger work?", "charger", must=(("gan",),), intent="info",
      tags=("question",)),
    S("does fast charging hurt the battery", "charger", must=(("fast", "pd", "qc", "quick"),),
      intent="info", tags=("no_qmark",)),
    S("can a macbook charger charge my phone?", "charger", must=(("usb-c", "type-c", "usb c",
      "pd"),), intent="info", tags=("question",)),
    S("wireless charging vs cable speed", "charger", must=(("wireless", "magsafe", "qi"),),
      intent="info", tags=("comparison", "no_qmark")),
    S("what wattage charger does a laptop need?", "charger", must=(("65w", "100w", "140w", "90w",
      "45w"),), intent="info", tags=("question",)),
    S("do i need a 65w charger", "charger", must=(("65w",),), intent="info", tags=("no_qmark",)),
    # power_bank
    S("how many times can 10000mah charge a phone?", "power_bank", must=(("10000",),),
      intent="info", tags=("question",)),
    S("can i take a power bank on a plane?", "power_bank", must=(("10000", "20000"),),
      intent="info", tags=("question",)),
    S("which power bank works with a macbook pro?", "power_bank", must=(("laptop", "65w", "100w",
      "140w"),), intent="info", tags=("question",)),
    S("is a magsafe battery pack worth it", "power_bank", must=(("magsafe", "magnetic"),),
      intent="info", tags=("no_qmark",)),
    S("solar power bank for camping any good", "power_bank", must=(("solar",),), intent="info",
      tags=("no_qmark",)),
    S("what capacity power bank for travel?", "power_bank", must=(("20000", "10000"),),
      intent="info", tags=("question",)),
)

BENCHMARK_SPECS: tuple[S, ...] = _SEARCH + _INFO
