"""
Generates data/books/the_lighthouse_keepers_secret.pdf using fpdf2.
Run once: uv run python scripts/create_story_pdf.py
"""

from fpdf import FPDF
from pathlib import Path


def clean(text: str) -> str:
    """Replace Unicode characters that Helvetica cannot encode."""
    return (
        text
        .replace("\u2014", "--")
        .replace("\u2013", "-")
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
    )


def heading(pdf: FPDF, text: str, size: int = 16) -> None:
    pdf.set_font("Helvetica", "B", size)
    pdf.cell(0, 10, clean(text), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)


def body(pdf: FPDF, text: str) -> None:
    pdf.set_font("Helvetica", "", 12)
    pdf.multi_cell(0, 7, clean(text))
    pdf.ln(3)


def build_pdf() -> FPDF:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)

    # ── Title page ────────────────────────────────────────────────────────────
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 26)
    pdf.ln(40)
    pdf.cell(0, 14, "The Lighthouse Keeper's Secret",
             align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(6)
    pdf.set_font("Helvetica", "I", 14)
    pdf.cell(0, 8, "A Short Story", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)
    pdf.set_font("Helvetica", "", 12)
    pdf.cell(0, 8, "by Eleanor Marsh", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(30)
    pdf.set_font("Helvetica", "I", 11)
    pdf.cell(0, 8, "First published 1987  --  Coastal Tales Press",
             align="C", new_x="LMARGIN", new_y="NEXT")

    # ── Chapter 1 ─────────────────────────────────────────────────────────────
    pdf.add_page()
    heading(pdf, "Chapter 1: The Storm")
    body(pdf, (
        "Old Thomas had kept the lighthouse at Cragmore Point for thirty-seven years. "
        "Every evening he climbed the iron spiral staircase, lit the great lamp, and watched "
        "its beam sweep across the dark water below. He knew every rock, every current, and "
        "every mood of that restless sea."
    ))
    body(pdf, (
        "On the night of the great November storm, the wind came screaming in from the north "
        "like something alive and angry. The waves crashed against the base of the tower with "
        "a sound like cannon fire, and the windows rattled in their frames. Thomas pulled on "
        "his oilskin coat and checked the lamp one last time before settling into his chair "
        "with a pot of strong tea."
    ))
    body(pdf, (
        "It was just past midnight when he heard it -- a sound that did not belong to the "
        "storm. Three sharp knocks on the lighthouse door, then silence. Thomas set down his "
        "mug and listened. The wind howled. The sea thundered. Then again: three knocks, "
        "deliberate and urgent."
    ))
    body(pdf, (
        "He took his lantern and descended the long staircase. When he opened the heavy door, "
        "a wall of rain and wind struck him full in the face. Standing in the doorway, soaked "
        "to the skin, was a young girl of perhaps twelve years, clutching a small wooden box "
        "to her chest as though her life depended on it."
    ))
    body(pdf, '"Please," she said. "I have something that must not be lost."')

    # ── Chapter 2 ─────────────────────────────────────────────────────────────
    pdf.add_page()
    heading(pdf, "Chapter 2: The Girl from the Sea")
    body(pdf, (
        "Thomas brought the girl inside and wrapped her in a wool blanket. Her name was Clara, "
        "she told him, and she had come from the fishing village of Dunmore, four miles along "
        "the coast. She had walked the cliff path alone, in the dark, in the middle of the "
        "worst storm in ten years."
    ))
    body(pdf, '"Why would you do such a thing?" Thomas asked, handing her a mug of hot cocoa.')
    body(pdf, (
        "Clara set the wooden box on the table between them. It was old -- the corners were "
        "worn smooth and the brass clasp had turned green with age. Carved into the lid were "
        "the words: For the one who watches over the sea."
    ))
    body(pdf, (
        '"It belonged to my grandmother," Clara said. "She told me that if anything ever '
        'happened to our family, I must bring it to the lighthouse keeper. She said the keeper '
        'would know what to do."'
    ))
    body(pdf, (
        "Thomas stared at the box for a long moment. He recognized it. He had last seen it "
        "forty years ago, in the hands of a young woman named Eliza -- a woman he had once "
        "loved, before the sea had taken him and kept him, and the years had done the rest."
    ))

    # ── Chapter 3 ─────────────────────────────────────────────────────────────
    pdf.add_page()
    heading(pdf, "Chapter 3: What the Box Contained")
    body(pdf, (
        "Thomas did not open the box that night. He made up a bed for Clara near the stove, "
        "listened to her breathing slow into sleep, and sat alone at the table until the first "
        "pale light appeared over the eastern horizon and the storm began to ease."
    ))
    body(pdf, (
        "When morning came and Clara woke, they opened the box together. Inside, wrapped in "
        "oilcloth, were three things: a folded letter, a brass compass, and a small photograph "
        "-- faded and water-stained -- of a man and a woman standing on these very lighthouse "
        "steps."
    ))
    body(pdf, (
        "The man in the photograph was young Thomas, his hair dark, his face unlined. The "
        "woman beside him was Eliza, laughing at whoever held the camera. On the back of the "
        "photograph, in her careful handwriting: Thomas and Eliza, 1961. The happiest summer."
    ))
    body(pdf, (
        "Clara watched the old man read the letter in silence. She did not ask what it said. "
        "Some things, she already understood at twelve years old, are not meant to be shared "
        "immediately. They need to be held quietly for a while, like a lit candle cupped in "
        "both hands against the wind."
    ))

    # ── Chapter 4 ─────────────────────────────────────────────────────────────
    pdf.add_page()
    heading(pdf, "Chapter 4: The Letter")
    body(pdf, (
        "The letter was written in the autumn of 1983, four years before Thomas received it. "
        "Eliza had known she was ill and had given the box to her granddaughter Clara with "
        "careful instructions."
    ))
    body(pdf, "The letter said, in part:")

    pdf.set_font("Helvetica", "I", 11)
    pdf.set_left_margin(25)
    pdf.multi_cell(0, 7, clean(
        "Dear Thomas,\n\n"
        "If you are reading this, then Clara has been brave enough to find you, and you are "
        "still keeping your watch at Cragmore Point. I always knew you would be.\n\n"
        "I want you to know that I never blamed you for staying. Some people are called to "
        "the land, and some to the sea, and some to stand between the two and tend the light. "
        "You were always the third kind.\n\n"
        "I had a good life, Thomas. A full one. But I kept the compass because it was yours "
        "first, and I want you to have it back now. Keep it until you find someone worth "
        "giving it to.\n\n"
        "With love, always,\n"
        "Eliza"
    ))
    pdf.set_left_margin(10)
    pdf.ln(4)

    body(pdf, (
        "Thomas folded the letter and placed it carefully back in the box. He looked at Clara "
        "-- this girl with Eliza's dark eyes and her grandmother's quiet steadiness -- and he "
        "made a decision."
    ))

    # ── Chapter 5 ─────────────────────────────────────────────────────────────
    pdf.add_page()
    heading(pdf, "Chapter 5: The Compass")
    body(pdf, (
        '"I want to show you something," Thomas said. He led Clara up the spiral staircase to '
        "the lamp room at the top of the lighthouse. The storm had passed completely now, and "
        "the morning sea lay flat and silver and impossibly still."
    ))
    body(pdf, (
        "From up here, you could see everything: the rocky headland, the scattered islands, "
        "the fishing boats already heading out from Dunmore, and beyond them, the open ocean "
        "stretching all the way to the edge of the world."
    ))
    body(pdf, (
        '"Your grandmother was right," Thomas said. "The compass belongs with someone who '
        'still has places left to go." He held it out to Clara. "I think that is you."'
    ))
    body(pdf, (
        "Clara took it with both hands. It was heavier than she expected -- solid brass, warm "
        "from being held. The needle swung once and then settled, pointing north with complete "
        "certainty."
    ))
    body(pdf, '"How do you know which way to go?" she asked.')
    body(pdf, (
        'Thomas smiled -- the first real smile in many years. "The compass tells you where '
        'north is," he said. "But you have to decide for yourself where you want to be."'
    ))

    # ── Chapter 6 ─────────────────────────────────────────────────────────────
    pdf.add_page()
    heading(pdf, "Chapter 6: After the Storm")
    body(pdf, (
        "Thomas walked Clara back to Dunmore along the cliff path. The storm had washed the "
        "world clean. Every puddle reflected the sky. The grass smelled of salt and rain. "
        "Gulls wheeled overhead, calling to each other in voices that sounded almost like "
        "laughter."
    ))
    body(pdf, (
        "At the edge of the village, Clara paused and looked back at the lighthouse. In the "
        "morning light it stood white and solid against the blue sky, its lamp dark now but "
        "its presence steady, the same as it had always been."
    ))
    body(pdf, '"Will you come to the village sometimes?" she asked.')
    body(pdf, (
        '"I might," Thomas said. It was not something he had done in years. Perhaps it was '
        "time."
    ))
    body(pdf, (
        "He watched her run the last stretch of path to her cottage, the brass compass "
        "catching the sun in her hand. Then he turned and walked back along the cliff, back "
        "to his tower, back to his watch."
    ))
    body(pdf, (
        "But something had changed. The lighthouse still stood between the land and the sea. "
        "Thomas still climbed the stairs each evening and lit the great lamp. The beam still "
        "swept its circle across the dark water."
    ))
    body(pdf, (
        "The difference was this: now, when ships far out at sea caught the light and steered "
        "toward safe harbor, Thomas no longer watched them arrive and felt nothing. He watched "
        "them arrive and felt glad. That, he thought, was enough. That was exactly enough."
    ))

    # ── End matter ────────────────────────────────────────────────────────────
    pdf.add_page()
    pdf.ln(60)
    pdf.set_font("Helvetica", "I", 14)
    pdf.cell(0, 10, "~ End ~", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(10)
    heading(pdf, "About the Author", size=12)
    body(pdf, (
        "Eleanor Marsh grew up on the coast of Cornwall, England. She worked as a schoolteacher "
        "for twenty years before publishing her first collection of short stories in 1982. Her "
        "writing is known for its quiet observation of ordinary lives lived near the sea. She "
        "received the Coastal Writing Prize in 1989 and the Southern England Fiction Award in "
        "1994. She lives in a cottage two miles from the shore and still walks the cliff paths "
        "every morning."
    ))

    return pdf


if __name__ == "__main__":
    out = Path("data/books/the_lighthouse_keepers_secret.pdf")
    out.parent.mkdir(parents=True, exist_ok=True)
    pdf = build_pdf()
    pdf.output(str(out))
    print(f"Created: {out}  ({out.stat().st_size:,} bytes)")
