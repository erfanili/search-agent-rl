"""E008 prompts (exps/E008-multihop-audit.md): P2 and P6 from E002 (unchanged), plus P2-MH.

P2-MH = I-NEU + two NEW demos in D-MIX's format and with similar <think> length:
  DIR_SPIDER  answers directly (no search), as D-MIX's DIR_MARS;
  MH_KILI     two dependent searches: the second query uses the answer found by the first
              ("country where Mount Kilimanjaro is located" -> Tanzania; "capital of Tanzania" -> Dodoma).
Neither demo question occurs in the E008 eval sets: checked 2026-11-27 against all of $DATA_ROOT/eval/*/*.jsonl
(MuSiQue / 2Wiki / HotpotQA / Bamboogle full dev, E001 / PopQA sets): "spider" occurs only in unrelated questions,
none about spider legs; "Kilimanjaro" once (2Wiki dev_3630, a film title); "Dodoma" 0.
Information blocks: what our retriever returned for the two demo queries on 2026-11-27 (e5 + IVF4096,SQ8, nprobe 64,
top-3), in the rollout's format (passages_to_string, cut to 500 Qwen2.5 tokens), frozen as literal strings (as E002).
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from E002_prompts import CONDITIONS as _C2, DEMOS as _D2, INSTR  # noqa: E402

INFO_KILI = "Doc 1(Title: \"Mount Kilimanjaro\") Mount Kilimanjaro Mount Kilimanjaro or just Kilimanjaro (), with its three volcanic cones, \"Kibo\", \"Mawenzi\", and \"Shira\", is a dormant volcano in Tanzania. It is the highest mountain in Africa, about from its base, and above sea level. The first people known to have reached the summit of the mountain were Hans Meyer and Ludwig Purtscheller in 1889. The mountain is part of the Kilimanjaro National Park and is a major climbing destination. The mountain has been the subject of many scientific studies because of its shrinking glaciers and disappearing ice fields. Kilimanjaro is a large stratovolcano and is composed\nDoc 2(Title: \"Tanzania\") Tanzania Tanzania (, ), officially the United Republic of Tanzania (), is a country in eastern Africa within the African Great Lakes region. It borders Uganda to the north; Kenya to the northeast; the Indian Ocean to the east; Mozambique and Malawi to the south; Zambia to the southwest; and Rwanda, Burundi, and the Democratic Republic of the Congo to the west. Mount Kilimanjaro, Africa's highest mountain, is in north-eastern Tanzania. Some prehistoric population migrations into Tanzania include Southern Cushitic speakers who moved south from Ethiopia; Eastern Cushitic people who moved into Tanzania from north of Lake Turkana about 2,000\nDoc 3(Title: \"Tanzania\") is the governing body for football in the country. Other popular sports include basketball, netball, boxing, volleyball, athletics, and rugby. Tanzania has a popular film industry known as Bongo Movie. Tanzania Tanzania (, ), officially the United Republic of Tanzania (), is a country in eastern Africa within the African Great Lakes region. It borders Uganda to the north; Kenya to the northeast; the Indian Ocean to the east; Mozambique and Malawi to the south; Zambia to the southwest; and Rwanda, Burundi, and the Democratic Republic of the Congo to the west. Mount Kilimanjaro, Africa's highest mountain, is in north-eastern"
INFO_TZCAP = "Doc 1(Title: \"Dar es Salaam\") Dar es Salaam Dar es Salaam (Dar) (from ', \"the house of peace\"; formerly Mzizima) is the former capital as well as the most populous city in Tanzania and a regionally important economic centre. Located on the Swahili coast, the city is one of the fastest growing cities in the world. Until 1974, Dar es Salaam served as Tanzania’s capital city, at which point the capital city commenced transferring to Dodoma, which was officially completed in 1996. However, as of 2018, it continues to remain a focus of central government bureaucracy, although this is in the process of fully moving\nDoc 2(Title: \"Dodoma\") Dodoma Dodoma (literally \"It has sunk\" in Gogo), officially Dodoma City, is the national capital of The United Republic Of Tanzania and the capital of Dodoma Region, with a population of 410,956. Located in the centre of the country, the town is west of the former capital at Dar es Salaam and south of Arusha, the headquarters of the East African Community. It is also north of Iringa through Mtera. It covers an area of of which is urbanized. Out of the total population, 199,487 people (48.5 percent) are male while 211,469 people (51.5 percent) are female. The average household\nDoc 3(Title: \"Tanzania\") with the Zanzibar Archipelago remaining a separate colonial jurisdiction. Following their respective independence in 1961 and 1963, the two entities merged in April 1964 to form the United Republic of Tanzania. The United Nations estimated Tanzania's population at /1e6 round 2 million. The population is composed of several ethnic, linguistic, and religious groups. The sovereign state of Tanzania is a presidential constitutional republic and since 1996 its official capital city has been Dodoma where the president's office, the National Assembly, and some government ministries are located. Dar es Salaam, the former capital, retains most government offices and is the country's"

Q_SPIDER = "Question: How many legs does a spider have?\n"
Q_KILI = "Question: What is the capital of the country where Mount Kilimanjaro is located?\n"
DIR_SPIDER = (Q_SPIDER + "<think> The question asks how many legs a spider has. "
              "Spiders are arachnids, and arachnids have eight legs. </think>\n"
              "<answer> eight </answer>")
MH_KILI = (Q_KILI + "<think> The question asks for the capital of the country where Mount Kilimanjaro is. "
           "I first need the country, so I will search for it. </think>\n"
           "<search> country where Mount Kilimanjaro is located </search>"
           "\n\n<information>" + INFO_KILI + "</information>\n\n"
           "<think> The results say Mount Kilimanjaro is in Tanzania. Now I need the capital of Tanzania, "
           "so I will search for it. </think>\n"
           "<search> capital of Tanzania </search>"
           "\n\n<information>" + INFO_TZCAP + "</information>\n\n"
           "<think> The results say the capital of Tanzania is Dodoma. </think>\n"
           "<answer> Dodoma </answer>")

DEMOS = dict(_D2)
DEMOS["D-MH"] = [DIR_SPIDER, MH_KILI]
CONDITIONS = {"P2": _C2["P2"], "P6": _C2["P6"], "P2-MH": ("I-NEU", "D-MH")}


def plain_prompt(condition, question):
    i, d = CONDITIONS[condition]
    return INSTR[i] + "\n\n" + "\n\n".join(DEMOS[d]) + f"\n\nQuestion: {question}\n"


def make_prompt(condition, kind, tokenizer, question):
    text = plain_prompt(condition, question)
    if kind == "plain":
        return text
    return tokenizer.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False)


if __name__ == "__main__":
    import sys
    print(plain_prompt(sys.argv[1] if len(sys.argv) > 1 else "P2-MH", "Who is the author of Example?"), end="|END\n")
