"""Defines the deterministic Amharic/Ethiopic symbol inventory for VITS."""

# The padding character (empty space in a batch)
_pad = "_"

# Punctuation from the Amharic reference inventory plus Ethiopic wordspace/full stop
# observed in CAC_DA_TTS_am_augmented.csv and standard Amharic sentences.
# Punctuation the model knows
_punctuation = " !\"'()-./:;?«»፡።፣፤፥፦፧፨፠–—‘’“”‹›"

# Digits, lowercase Latin/IPA characters, and Ethiopic syllabary (including ቨ-ቯ and ጘ-ጟ
# where ቨ-ቯ and ጛ were observed in CAC_DA_TTS_am_augmented.csv).
# All letters and digits the model knows
_letters = (
    "0123456789abcdefghijklmnopqrstuvwxyz"
    "äħəɡɨɲʃʒʔʕʼ"
    "ሀሁሂሃሄህሆ"
    "ለሉሊላሌልሎሏ"
    "ሐሑሒሓሔሕሖ"
    "መሙሚማሜምሞሟ"
    "ሠሡሢሣሤሥሦ"
    "ረሩሪራሬርሮሯ"
    "ሰሱሲሳሴስሶሷ"
    "ሸሹሺሻሼሽሾሿ"
    "ቀቁቂቃቄቅቆቈቊቋቌቍ"
    "በቡቢባቤብቦቧ"
    "ቨቩቪቫቬቭቮቯ"
    "ተቱቲታቴትቶቷ"
    "ቸቹቺቻቼችቾቿ"
    "ኀኁኂኃኄኅኆኈኊኋኌኍ"
    "ነኑኒናኔንኖኗ"
    "ኘኙኚኛኜኝኞኟ"
    "አኡኢኣኤእኦኧ"
    "ከኩኪካኬክኮኰኲኳኴኵ"
    "ኸኹኺኻኼኽኾ"
    "ወዉዊዋዌውዎ"
    "ዐዑዒዓዔዕዖ"
    "ዘዙዚዛዜዝዞዟ"
    "ዠዡዢዣዤዥዦዧ"
    "የዩዪያዬይዮ"
    "ደዱዲዳዴድዶዷ"
    "ጀጁጂጃጄጅጆጇ"
    "ገጉጊጋጌግጎጐጒጓጔጕ"
    "ጘጙጚጛጜጝጞጟ"
    "ጠጡጢጣጤጥጦጧ"
    "ጨጩጪጫጬጭጮጯ"
    "ጰጱጲጳጴጵጶጷ"
    "ጸጹጺጻጼጽጾጿ"
    "ፀፁፂፃፄፅፆ"
    "ፈፉፊፋፌፍፎፏ"
    "ፐፑፒፓፔፕፖፗ"
)

# Deterministic, deduplicated symbol list with _pad at index 0 (required for add_blank).
# The final list, without repeats
symbols = list(dict.fromkeys([_pad] + list(_punctuation) + list(_letters)))

# Special symbol ids
# Number of the padding character
PAD_ID = symbols.index(_pad)
# Number of the space
SPACE_ID = symbols.index(" ")
