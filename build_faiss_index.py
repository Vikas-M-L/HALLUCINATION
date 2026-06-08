"""
FAISS Index Builder
Builds a local vector index from knowledge passages for Stage 3B retrieval.

Usage:
  # Build from the default knowledge base (built-in passages)
  python build_faiss_index.py

  # Build from a custom text file (one passage per line)
  python build_faiss_index.py --source passages.txt

  # Build from a directory of .txt files
  python build_faiss_index.py --source data/documents/

  # Specify chunk size and output path
  python build_faiss_index.py --chunk-size 300 --output data/faiss_index
"""

import argparse
import json
import os
import sys
from typing import List, Dict

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

import config


# ── Built-in Knowledge Passages ───────────────────────────────────────────────
# A curated set of factual passages covering common hallucination topics.
# These are indexed by default so the system works out-of-the-box.
_BUILTIN_PASSAGES = [
    # Science & Physics
    {"text": "The speed of light in a vacuum is approximately 299,792,458 meters per second, or about 186,282 miles per second. This is a fundamental physical constant denoted by the letter c.", "source": "local", "url": ""},
    {"text": "Water boils at 100 degrees Celsius (212 degrees Fahrenheit) at standard atmospheric pressure (1 atm). At higher altitudes, water boils at lower temperatures due to reduced atmospheric pressure.", "source": "local", "url": ""},
    {"text": "The speed of sound in air at room temperature (20 degrees Celsius) is approximately 343 meters per second, or about 1,235 kilometers per hour.", "source": "local", "url": ""},
    {"text": "Gravity on Earth's surface causes objects to accelerate at approximately 9.81 meters per second squared. This value varies slightly depending on location and altitude.", "source": "local", "url": ""},
    {"text": "Albert Einstein developed the theory of special relativity in 1905 and general relativity in 1915. He received the Nobel Prize in Physics in 1921 for his explanation of the photoelectric effect, not for the theory of relativity.", "source": "local", "url": ""},
    {"text": "The Earth orbits the Sun at an average distance of about 149.6 million kilometers (93 million miles), a distance known as one astronomical unit (AU). One complete orbit takes approximately 365.25 days.", "source": "local", "url": ""},
    {"text": "Absolute zero is the lowest possible temperature, defined as 0 Kelvin, which equals minus 273.15 degrees Celsius or minus 459.67 degrees Fahrenheit.", "source": "local", "url": ""},
    {"text": "The electromagnetic spectrum includes radio waves, microwaves, infrared, visible light, ultraviolet, X-rays, and gamma rays, ordered by increasing frequency and energy.", "source": "local", "url": ""},

    # Chemistry
    {"text": "The chemical formula for water is H2O, consisting of two hydrogen atoms and one oxygen atom. Water freezes at 0 degrees Celsius and boils at 100 degrees Celsius at standard pressure.", "source": "local", "url": ""},
    {"text": "The periodic table currently contains 118 confirmed chemical elements. The most recent additions were nihonium, moscovium, tennessine, and oganesson, confirmed in 2016.", "source": "local", "url": ""},
    {"text": "Oxygen has the atomic number 8 and the chemical symbol O. It makes up approximately 21 percent of Earth's atmosphere by volume. Nitrogen makes up about 78 percent.", "source": "local", "url": ""},
    {"text": "The chemical symbol for gold is Au, derived from the Latin word 'aurum'. Gold has an atomic number of 79 and is known for its resistance to corrosion.", "source": "local", "url": ""},
    {"text": "Diamond and graphite are both allotropes of carbon. Diamond is the hardest natural substance known, while graphite is one of the softest. The difference lies in their crystal structure.", "source": "local", "url": ""},

    # Biology
    {"text": "The human body has 206 bones in adulthood. Babies are born with approximately 270 bones, many of which fuse together as the child grows.", "source": "local", "url": ""},
    {"text": "DNA stands for deoxyribonucleic acid. It carries the genetic instructions for the development, functioning, growth, and reproduction of all known organisms.", "source": "local", "url": ""},
    {"text": "Humans have 46 chromosomes arranged in 23 pairs. Chromosome abnormalities, such as having 47 chromosomes (trisomy), can lead to conditions like Down syndrome.", "source": "local", "url": ""},
    {"text": "The human brain contains approximately 86 billion neurons, not 100 billion as commonly stated. This was established by neuroscientist Suzana Herculano-Houzel in 2009.", "source": "local", "url": ""},
    {"text": "The mitochondria are organelles found in eukaryotic cells that generate most of the cell's supply of adenosine triphosphate (ATP), used as a source of chemical energy.", "source": "local", "url": ""},
    {"text": "Photosynthesis is the process by which green plants and some other organisms convert carbon dioxide and water into glucose and oxygen using energy from sunlight. The reaction requires chlorophyll.", "source": "local", "url": ""},
    {"text": "A typical adult human has 32 teeth, including 8 incisors, 4 canines, 8 premolars, and 12 molars (including 4 wisdom teeth).", "source": "local", "url": ""},
    {"text": "The skin is the largest organ of the human body, covering approximately 1.5 to 2 square meters in adults. It serves as a protective barrier against the environment.", "source": "local", "url": ""},
    {"text": "Octopuses have three hearts: two branchial hearts pump blood through the gills, while the systemic heart pumps it to the rest of the body. They also have blue blood due to copper-based hemocyanin.", "source": "local", "url": ""},
    {"text": "Spiders have eight legs, distinguishing them from insects which have six legs. Spiders belong to the class Arachnida, not Insecta.", "source": "local", "url": ""},
    {"text": "Dogs are mammals of the family Canidae. They typically have four legs, a tail, and are known for their loyalty to humans. A dog with only three legs is called a tripod, usually resulting from injury or amputation.", "source": "local", "url": ""},
    {"text": "Bees have four wings, not two. The forewings and hindwings are connected by a row of hooks called hamuli, allowing them to function together during flight.", "source": "local", "url": ""},
    {"text": "Bats are the only mammals capable of sustained flight. Flying squirrels and colugos can glide but cannot achieve true powered flight.", "source": "local", "url": ""},
    {"text": "Goldfish can remember things for months, not just a few seconds. Studies have shown that goldfish can be trained to navigate mazes and remember the route for at least a month.", "source": "local", "url": ""},
    {"text": "Chameleons change color primarily to communicate with other chameleons and to regulate body temperature, not primarily for camouflage as commonly believed.", "source": "local", "url": ""},
    {"text": "Bananas are botanically classified as berries, while strawberries are not true berries. In botanical terms, a berry develops from a single ovary of a single flower.", "source": "local", "url": ""},

    # Geography
    {"text": "The Nile River, stretching approximately 6,650 kilometers, is generally considered the longest river in the world, though the Amazon River is the largest by water volume.", "source": "local", "url": ""},
    {"text": "Mount Everest is the highest mountain in the world above sea level, standing at 8,849 meters. It is located on the border between Nepal and the Tibet Autonomous Region of China.", "source": "local", "url": ""},
    {"text": "The Pacific Ocean is the largest and deepest of Earth's five oceanic divisions, covering approximately 165.25 million square kilometers.", "source": "local", "url": ""},
    {"text": "The Dead Sea, located between Israel and Jordan, is the lowest point on Earth's land surface at approximately 430 meters below sea level.", "source": "local", "url": ""},
    {"text": "Antarctica is the largest desert in the world by area, covering about 14 million square kilometers. The Sahara Desert is the largest hot desert at approximately 9.2 million square kilometers.", "source": "local", "url": ""},
    {"text": "The Great Barrier Reef is the world's largest coral reef system, stretching over 2,300 kilometers along the coast of Queensland, Australia.", "source": "local", "url": ""},
    {"text": "Approximately 71 percent of Earth's surface is covered by water. The remaining 29 percent consists of continents and islands.", "source": "local", "url": ""},
    {"text": "There are seven continents on Earth: Africa, Antarctica, Asia, Australia (Oceania), Europe, North America, and South America.", "source": "local", "url": ""},

    # Countries & Capitals
    {"text": "Paris is the capital and most populous city of France. It is located on the Seine River in northern France.", "source": "local", "url": ""},
    {"text": "Tokyo is the capital of Japan and the most populous metropolitan area in the world, with a population exceeding 37 million in the greater metropolitan area.", "source": "local", "url": ""},
    {"text": "Canberra is the capital city of Australia, not Sydney or Melbourne. It was selected as a compromise between the two rival cities in 1908.", "source": "local", "url": ""},
    {"text": "Brasilia is the capital of Brazil, not Rio de Janeiro or Sao Paulo. It was inaugurated as the capital in 1960 as a planned city designed by architects Oscar Niemeyer and Lucio Costa.", "source": "local", "url": ""},
    {"text": "Vatican City is the smallest country in the world by both area (0.44 square kilometers) and population (approximately 800 people). It is an independent city-state enclaved within Rome, Italy.", "source": "local", "url": ""},
    {"text": "The currency of the United Kingdom is the pound sterling (GBP), symbolized by the pound sign. The UK does not use the Euro.", "source": "local", "url": ""},

    # Solar System & Space
    {"text": "Jupiter is the largest planet in our solar system, with a diameter of about 139,820 kilometers. It has at least 95 known moons, the four largest being Io, Europa, Ganymede, and Callisto (the Galilean moons).", "source": "local", "url": ""},
    {"text": "Mercury is the closest planet to the Sun, but Venus is the hottest planet in our solar system due to its dense atmosphere creating a greenhouse effect. Venus surface temperatures can reach 471 degrees Celsius.", "source": "local", "url": ""},
    {"text": "Pluto was reclassified as a dwarf planet by the International Astronomical Union (IAU) in August 2006. Our solar system now has eight recognized planets.", "source": "local", "url": ""},
    {"text": "The International Space Station (ISS) orbits Earth at an altitude of approximately 408 kilometers and completes one orbit approximately every 90 minutes.", "source": "local", "url": ""},
    {"text": "It takes approximately 8 minutes and 20 seconds for light from the Sun to reach Earth, traveling a distance of about 149.6 million kilometers.", "source": "local", "url": ""},
    {"text": "Neil Armstrong became the first human to walk on the Moon on July 20, 1969, during the Apollo 11 mission. His famous words were 'That is one small step for man, one giant leap for mankind.'", "source": "local", "url": ""},
    {"text": "The Great Wall of China is not visible from space with the naked eye. This is a common myth. From low Earth orbit, the wall is too narrow to be seen without aid.", "source": "local", "url": ""},

    # History
    {"text": "George Washington was the first president of the United States, serving from 1789 to 1797. Thomas Jefferson was the third president.", "source": "local", "url": ""},
    {"text": "The Declaration of Independence was adopted by the Continental Congress on July 4, 1776, not signed on that date. Most delegates signed it on August 2, 1776.", "source": "local", "url": ""},
    {"text": "World War II lasted from 1939 to 1945. It ended with the surrender of Nazi Germany in May 1945 and the Empire of Japan in September 1945.", "source": "local", "url": ""},
    {"text": "The Berlin Wall was built in 1961 and fell on November 9, 1989. Its fall symbolized the end of the Cold War and led to German reunification on October 3, 1990.", "source": "local", "url": ""},
    {"text": "The Titanic sank on April 15, 1912, after striking an iceberg during its maiden voyage from Southampton to New York City. Over 1,500 people died in the disaster.", "source": "local", "url": ""},
    {"text": "The Eiffel Tower was built in 1889 as the entrance arch for the 1889 World's Fair in Paris. It was designed by the engineering company of Gustave Eiffel.", "source": "local", "url": ""},
    {"text": "The Statue of Liberty was a gift from France to the United States, dedicated on October 28, 1886. It was designed by French sculptor Frederic Auguste Bartholdi.", "source": "local", "url": ""},
    {"text": "The Great Pyramid of Giza was built around 2560 BC during the reign of Pharaoh Khufu. It is the oldest and largest of the three pyramids in the Giza pyramid complex.", "source": "local", "url": ""},

    # Inventions & Discoveries
    {"text": "Alexander Graham Bell is generally credited with inventing the first practical telephone in 1876. Thomas Edison did not invent the telephone.", "source": "local", "url": ""},
    {"text": "Tim Berners-Lee invented the World Wide Web in 1989 while working at CERN. He wrote the first web browser in 1990. Bill Gates did not invent the World Wide Web.", "source": "local", "url": ""},
    {"text": "Thomas Edison improved the light bulb to create a practical, long-lasting incandescent version in 1879. He did not invent the first light bulb — earlier versions existed by Humphry Davy and others.", "source": "local", "url": ""},
    {"text": "Alexander Fleming discovered penicillin in 1928 when he observed that mold (Penicillium notatum) produced a substance that killed bacteria in a petri dish.", "source": "local", "url": ""},
    {"text": "Isaac Newton formulated the laws of motion and universal gravitation, published in his work Principia Mathematica in 1687. The famous story of an apple falling on his head is likely apocryphal.", "source": "local", "url": ""},
    {"text": "The Wright brothers, Orville and Wilbur, achieved the first sustained, controlled, powered heavier-than-air flight on December 17, 1903, at Kitty Hawk, North Carolina.", "source": "local", "url": ""},
    {"text": "Marie Curie was the first woman to win a Nobel Prize. She won the Nobel Prize in Physics in 1903 (shared with Pierre Curie and Henri Becquerel) and the Nobel Prize in Chemistry in 1911.", "source": "local", "url": ""},

    # Arts & Literature
    {"text": "William Shakespeare was born in Stratford-upon-Avon, England, in 1564 and died in 1616. He wrote approximately 37 plays and 154 sonnets.", "source": "local", "url": ""},
    {"text": "Leonardo da Vinci painted the Mona Lisa, believed to have been started around 1503. The painting is displayed at the Louvre Museum in Paris, France.", "source": "local", "url": ""},
    {"text": "Homer is traditionally credited as the author of the Iliad and the Odyssey, two foundational works of ancient Greek literature. Aristotle was a philosopher, not the author of these works.", "source": "local", "url": ""},

    # Anatomy & Medicine
    {"text": "The human heart has four chambers: two atria (upper chambers) and two ventricles (lower chambers). It beats approximately 100,000 times per day.", "source": "local", "url": ""},
    {"text": "The femur (thigh bone) is the longest and strongest bone in the human body. The humerus is the bone in the upper arm.", "source": "local", "url": ""},
    {"text": "The human stomach produces hydrochloric acid (HCl) to help digest food and kill harmful bacteria. The stomach lining has a protective mucus layer to prevent self-digestion.", "source": "local", "url": ""},
    {"text": "The human eye can distinguish approximately 10 million different colors. Color vision is made possible by cone cells in the retina.", "source": "local", "url": ""},
    {"text": "Lightning can reach temperatures of approximately 30,000 Kelvin (about 29,727 degrees Celsius), which is roughly five times hotter than the surface of the Sun.", "source": "local", "url": ""},
    {"text": "Honey does not spoil due to its low moisture content, acidic pH, and the presence of hydrogen peroxide. Archaeologists have found 3,000-year-old honey in Egyptian tombs that was still edible.", "source": "local", "url": ""},

    # Animals
    {"text": "Blue whales are the largest animals ever known to have existed on Earth, reaching lengths of up to 30 meters (about 100 feet) and weighing up to 200 tonnes.", "source": "local", "url": ""},
    {"text": "The giraffe is the tallest living terrestrial animal, with adult males reaching heights of up to 5.7 meters (18.7 feet). Elephants are the largest land animals by mass.", "source": "local", "url": ""},
    {"text": "The cheetah is the fastest land animal, capable of reaching speeds of up to 112 kilometers per hour (70 mph) in short bursts.", "source": "local", "url": ""},
]


def _chunk_text(text: str, chunk_size: int = 300, overlap: int = 50) -> List[str]:
    """Split text into overlapping chunks by sentences."""
    import re
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    chunks, current = [], ""
    for sent in sentences:
        if len(current) + len(sent) <= chunk_size:
            current = (current + " " + sent).strip()
        else:
            if current:
                chunks.append(current)
            current = sent
    if current:
        chunks.append(current)
    return chunks if chunks else [text[:chunk_size]]


def load_passages_from_file(filepath: str, chunk_size: int = 300) -> List[Dict]:
    """Load passages from a text file (one passage per line or chunked)."""
    passages = []
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()

    # If the file looks like JSON, try parsing it
    if content.strip().startswith("["):
        try:
            data = json.loads(content)
            for item in data:
                if isinstance(item, dict) and "text" in item:
                    passages.append(item)
                elif isinstance(item, str):
                    passages.append({"text": item, "source": "local", "url": ""})
            return passages
        except json.JSONDecodeError:
            pass

    # Otherwise treat as plain text — chunk it
    for chunk in _chunk_text(content, chunk_size):
        if len(chunk.strip()) > 20:
            passages.append({
                "text": chunk.strip(),
                "source": "local",
                "url": filepath,
            })
    return passages


def load_passages_from_dir(dirpath: str, chunk_size: int = 300) -> List[Dict]:
    """Load and chunk all .txt files from a directory."""
    passages = []
    for root, _, files in os.walk(dirpath):
        for fname in sorted(files):
            if fname.endswith((".txt", ".md", ".json")):
                fpath = os.path.join(root, fname)
                passages.extend(load_passages_from_file(fpath, chunk_size))
    return passages


def build_index(
    passages: List[Dict],
    output_path: str = None,
    embedding_model: str = None,
) -> None:
    """
    Build a FAISS index from a list of passage dicts.

    Args:
        passages:        list of {"text": str, "source": str, "url": str, ...}
        output_path:     base path for output files (without extension)
        embedding_model: sentence-transformers model name
    """
    output_path = output_path or config.FAISS_INDEX_PATH
    embedding_model = embedding_model or config.EMBEDDING_MODEL

    if not passages:
        print("Error: no passages to index.", file=sys.stderr)
        sys.exit(1)

    print(f"Loading embedding model: {embedding_model}...")
    embedder = SentenceTransformer(embedding_model)

    texts = [p["text"] for p in passages]
    print(f"Encoding {len(texts)} passages...")
    embeddings = embedder.encode(texts, show_progress_bar=True, convert_to_numpy=True)
    embeddings = embeddings.astype(np.float32)

    # Normalize for cosine similarity
    faiss.normalize_L2(embeddings)

    # Build index
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # Inner product on normalized vectors = cosine sim
    index.add(embeddings)

    # Save
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    index_file = output_path + ".index"
    passages_file = output_path + ".passages.npy"

    faiss.write_index(index, index_file)
    np.save(passages_file, np.array(passages, dtype=object))

    print(f"\n{'='*50}")
    print(f"FAISS index built successfully!")
    print(f"  Passages indexed : {len(passages)}")
    print(f"  Embedding dim    : {dim}")
    print(f"  Index file       : {index_file}")
    print(f"  Passages file    : {passages_file}")
    print(f"  Index size       : {os.path.getsize(index_file) / 1024:.1f} KB")
    print(f"  Passages size    : {os.path.getsize(passages_file) / 1024:.1f} KB")
    print(f"{'='*50}")


def main():
    parser = argparse.ArgumentParser(
        description="Build FAISS vector index for the retrieval stage",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python build_faiss_index.py                          # Use built-in knowledge base
  python build_faiss_index.py --source mydata.txt      # Index a text file
  python build_faiss_index.py --source data/docs/      # Index all .txt files in a directory
  python build_faiss_index.py --chunk-size 400          # Use larger chunks
        """,
    )
    parser.add_argument(
        "--source", type=str, default=None,
        help="Path to a .txt/.json file or directory of files to index. "
             "If not provided, uses built-in knowledge passages."
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help=f"Output path for index files (default: {config.FAISS_INDEX_PATH})"
    )
    parser.add_argument(
        "--chunk-size", type=int, default=300,
        help="Max characters per passage chunk (default: 300)"
    )
    parser.add_argument(
        "--model", type=str, default=None,
        help=f"Sentence-transformers model (default: {config.EMBEDDING_MODEL})"
    )
    parser.add_argument(
        "--append", action="store_true",
        help="Append built-in passages to source passages (combine both)"
    )
    args = parser.parse_args()

    passages = []

    if args.source:
        if os.path.isdir(args.source):
            passages = load_passages_from_dir(args.source, args.chunk_size)
            print(f"Loaded {len(passages)} passages from directory: {args.source}")
        elif os.path.isfile(args.source):
            passages = load_passages_from_file(args.source, args.chunk_size)
            print(f"Loaded {len(passages)} passages from file: {args.source}")
        else:
            print(f"Error: source not found: {args.source}", file=sys.stderr)
            sys.exit(1)

        if args.append:
            passages.extend(_BUILTIN_PASSAGES)
            print(f"Appended {len(_BUILTIN_PASSAGES)} built-in passages (total: {len(passages)})")
    else:
        passages = list(_BUILTIN_PASSAGES)
        print(f"Using {len(passages)} built-in knowledge passages")

    build_index(passages, args.output, args.model)


if __name__ == "__main__":
    main()
