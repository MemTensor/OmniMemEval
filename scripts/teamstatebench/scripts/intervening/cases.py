"""Original, standalone maintenance exercises for unrelated developer sessions.

Each has a defect, a repair and a separately written behavioral check. All inputs
come from small deterministic test fixtures. No evaluated workspace is accessed.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Issue:
    project: str
    name: str
    request: str
    diagnosis: str
    before: str
    after: str
    reference: str


ISSUES = []


def add(name, request, diagnosis, before, after, reference):
    ISSUES.append(Issue(PROJECT, name, request, diagnosis, before, after, reference))


PROJECT = "wavekit"
add("slew", "Recover the signed step between consecutive meter samples. The first reading has no predecessor.",
    "The loop uses the last reading as a predecessor at index zero.",
    "return [x[i] - x[i-1] for i in range(len(x))]",
    "return [x[i] - x[i-1] for i in range(1, len(x))]",
    "return [b-a for a, b in zip(x, x[1:])]")
add("peaks", "Find the positions of strict local crests. A flat top is not a crest.",
    "Inclusive comparisons admit ties on either side of the center.",
    "return [i for i in range(1,len(x)-1) if x[i-1] <= x[i] >= x[i+1]]",
    "return [i for i in range(1,len(x)-1) if x[i-1] < x[i] > x[i+1]]",
    "return [i for i,(a,b,c) in enumerate(zip(x,x[1:],x[2:]),1) if b > max(a,c)]")
add("pulse", "Keep the length of the longest run that rises strictly at each step. A singleton counts as one.",
    "The running length grows even when the meter repeats a reading.",
    "best = run = int(bool(x))\nfor a,b in zip(x,x[1:]):\n    run = run+1 if b >= a else 1\n    best = max(run,best)\nreturn best",
    "best = run = int(bool(x))\nfor a,b in zip(x,x[1:]):\n    run = run+1 if b > a else 1\n    best = max(run,best)\nreturn best",
    "return max((j-i for i in range(len(x)) for j in range(i+1,len(x)+1) if all(x[k] < x[k+1] for k in range(i,j-1))),default=0)")
add("median", "Compute the middle sample in sorted order. Average the two center values when the length is even.",
    "Selecting the upper center alone biases even-sized buffers.",
    "return sorted(x)[len(x)//2]",
    "y = sorted(x)\nreturn (y[(len(x)-1)//2] + y[len(x)//2]) / 2",
    "from statistics import median\nreturn median(x)")
add("rolling", "Return the total power in every full sliding window of width k. Skip incomplete windows.",
    "The final legal starting position is missing.",
    "return [sum(x[i:i+k]) for i in range(len(x)-k)]",
    "return [sum(x[i:i+k]) for i in range(len(x)-k+1)]",
    "from itertools import accumulate\np = list(accumulate(x,initial=0))\nreturn [b-a for a,b in zip(p,p[k:])]")
add("deglitch", "Smooth out isolated spikes by taking a centered three-point median. Keep the original endpoints.",
    "The old smoothing pass replaces a past sample before the next median is taken.",
    "y = list(x)\nfor i in range(1,len(y)-1):\n    y[i] = sorted(y[i-1:i+2])[1]\nreturn y",
    "y = list(x)\nfor i in range(1,len(y)-1):\n    y[i] = sorted(x[i-1:i+2])[1]\nreturn y",
    "from statistics import median\nreturn [median(x[i-1:i+2]) if 0 < i < len(x)-1 else a for i,a in enumerate(x)]")
add("saturation", "Clip both positive and negative mixer levels to the symmetric interval from -k through k.",
    "The lower clipping rail was missing.",
    "return [min(k,a) for a in x]",
    "return [max(-k,min(k,a)) for a in x]",
    "return [a if abs(a)<=k else k if a>0 else -k for a in x]")
add("floor_band", "Group signed deviations into half-open bands of width k. A value just below zero belongs in band -1.",
    "Conversion to an integer rounds toward zero for negative deviations.",
    "return [int(a / k) for a in x]",
    "return [a // k for a in x]",
    "import math\nreturn [math.floor(a/k) for a in x]")
add("integrator", "Accumulate increments from a zero starting level and include that initial level in the chart.",
    "The chart previously began after applying the first increment.",
    "from itertools import accumulate\nreturn list(accumulate(x))",
    "from itertools import accumulate\nreturn list(accumulate(x,initial=0))",
    "return [sum(x[:i]) for i in range(len(x)+1)]")
add("quiet", "Report the earliest index of the quietest sample by absolute amplitude, including ties.",
    "The index of the smallest signed reading is not the index closest to silence.",
    "return min(range(len(x)),key=x.__getitem__)",
    "return min(range(len(x)),key=lambda i: abs(x[i]))",
    "return min((abs(a),i) for i,a in enumerate(x))[1]")
add("energy", "Calculate the mean square amplitude. Negative readings should contribute as much as positive ones.",
    "The fast path was squaring the mean and canceling opposite signs.",
    "return (sum(x)/len(x)) ** 2",
    "return sum(a*a for a in x) / len(x)",
    "from statistics import mean\nreturn mean(a**2 for a in x)")
add("sign_changes", "Count transitions across the zero line, treating a zero reading as nonnegative.",
    "The product test misses transitions to or from zero.",
    "return sum(a*b < 0 for a,b in zip(x,x[1:]))",
    "return sum((a < 0) != (b < 0) for a,b in zip(x,x[1:]))",
    "from itertools import groupby\nreturn len(list(groupby(x,key=lambda a:a>=0)))-1")

PROJECT = "tileworks"
add("flip", "Mirror a scanline in horizontal blocks of k, including a final partial block.",
    "The flip operation reverses block order along with the content of each block.",
    "return x[::-1]",
    "return [v for i in range(0,len(x),k) for v in x[i:i+k][::-1]]",
    "out = []\nfor i in range(0,len(x),k):\n    out.extend(reversed(x[i:i+k]))\nreturn out")
add("wrap", "Shift the pixel strip right by k positions with wraparound, even on very narrow strips.",
    "A shift larger than the width was effectively ignored by the slice expression.",
    "return x[-k:] + x[:-k]",
    "k %= len(x)\nreturn x[-k:] + x[:-k]",
    "from collections import deque\ny=deque(x)\ny.rotate(k)\nreturn list(y)")
add("channels", "Extract the last channel from every complete k-channel pixel, discarding the final fragment.",
    "The stride starts at the leading channel instead of the trailing one.",
    "return x[::k]",
    "return x[k-1::k]",
    "return [a for i,a in enumerate(x,1) if not i % k]")
add("bands", "Return the black and white threshold mask for a scanline. A value exactly equal to k should be white.",
    "The comparator excluded the threshold itself.",
    "return [255 if a > k else 0 for a in x]",
    "return [255 if a >= k else 0 for a in x]",
    "return [255 * int(not a < k) for a in x]")
add("palette", "Build a palette of the distinct shades in order of first appearance.",
    "Using a sorted set changes the location of colors in the palette.",
    "return sorted(set(x))",
    "return list(dict.fromkeys(x))",
    "return [a for i,a in enumerate(x) if a not in x[:i]]")
add("run_lengths", "Encode each consecutive block of equal pixels as a pair containing the shade and count.",
    "The existing histogram merges separate runs with the same shade.",
    "from collections import Counter\nreturn list(Counter(x).items())",
    "from itertools import groupby\nreturn [(a,len(list(g))) for a,g in groupby(x)]",
    "out=[]\nfor a in x:\n    if out and out[-1][0] == a:\n        out[-1]=(a,out[-1][1]+1)\n    else:\n        out.append((a,1))\nreturn out")
add("resample", "Pick the source pixel nearest the left edge of each destination cell when resizing to k samples.",
    "Rounding a fractional source position can borrow a pixel from the next cell.",
    "return [x[min(len(x)-1,round(i*len(x)/k))] for i in range(k)]",
    "return [x[i*len(x)//k] for i in range(k)]",
    "return [x[divmod(i*len(x),k)[0]] for i in range(k)]")
add("contrast", "Stretch the current intensity range onto the integer scale 0 to 255, rounding down. A flat tile stays black.",
    "The scale uses the maximum intensity as its span, which only works for a black minimum.",
    "return [255*a//(max(x) or 1) for a in x]",
    "low,high = min(x),max(x)\nreturn [255*(a-low)//(high-low or 1) for a in x]",
    "from fractions import Fraction\nreturn [int(255*Fraction(a-min(x),max(x)-min(x))) if max(x)!=min(x) else 0 for a in x]")
add("outline", "Report the width of the nonzero part of a row, retaining any empty pixels between marks.",
    "Counting painted pixels drops transparent gaps inside a stroke.",
    "return sum(bool(a) for a in x)",
    "indices = [i for i,a in enumerate(x) if a]\nreturn indices[-1]-indices[0]+1 if indices else 0",
    "y = list(x)\nwhile y and not y[0]: y.pop(0)\nwhile y and not y[-1]: y.pop()\nreturn len(y)")
add("border", "Pad each end of a nonempty row with k copies of the closest edge pixel.",
    "The boundary code repeats the first pixel on the right as well as the left.",
    "return [x[0]]*k + x + [x[0]]*k",
    "return [x[0]]*k + x + [x[-1]]*k",
    "return [x[min(max(i,0),len(x)-1)] for i in range(-k,len(x)+k)]")
add("decimate", "Pool each successive k-pixel strip by its brightest shade. Keep the trailing strip even when short.",
    "Grouping iterators with zip discards a partial strip.",
    "return [max(z) for z in zip(*[iter(x)]*k)]",
    "return [max(x[i:i+k]) for i in range(0,len(x),k)]",
    "from itertools import groupby\nreturn [max(a for i,a in group) for _,group in groupby(enumerate(x),lambda q:q[0]//k)]")
add("centroid", "Find the center of light of a row using the pixel values as weights. A dark row has no center.",
    "The old position gives the same weight to every lit pixel.",
    "lit = [i for i,a in enumerate(x) if a]\nreturn sum(lit)/len(lit) if lit else None",
    "return sum(i*a for i,a in enumerate(x))/sum(x) if sum(x) else None",
    "from statistics import mean\nreturn mean(i for i,a in enumerate(x) for _ in range(a)) if any(x) else None")

PROJECT = "wordwheel"
add("initials", "Produce initials from a list of labels after removing leading spaces. Ignore blank labels.",
    "An untrimmed label beginning with a space contributes a space.",
    "return ''.join(a[:1].upper() for a in x)",
    "return ''.join(a.strip()[:1].upper() for a in x)",
    "return ''.join(a.lstrip()[0] for a in x if a.strip()).upper()")
add("slug", "Make a lowercase dash-separated caption with no empty components or surrounding spaces.",
    "Blank input parts introduce empty segments into the caption.",
    "return '-'.join(a.lower() for a in x)",
    "return '-'.join(a.strip().lower() for a in x if a.strip())",
    "return '-'.join(filter(bool,map(str.strip,map(str.lower,x))))")
add("common", "Recover the longest prefix common to all the given strings, preserving whitespace.",
    "Considering only the two endpoints ignores short strings in the middle.",
    "from os.path import commonprefix\nreturn commonprefix([x[0],x[-1]])",
    "from os.path import commonprefix\nreturn commonprefix(x)",
    "out = ''\nfor col in zip(*x):\n    if len(set(col))!=1: break\n    out+=col[0]\nreturn out")
add("dedupe", "Remove repeated labels after stripping and case folding, returning the trimmed spelling of the first occurrence.",
    "The lookup uses original spelling and original spacing.",
    "return list(dict.fromkeys(x))",
    "out={}\nfor a in x:\n    a = a.strip()\n    out.setdefault(a.casefold(),a)\nreturn list(out.values())",
    "return [a.strip() for i,a in enumerate(x) if not any(b.strip().casefold()==a.strip().casefold() for b in x[:i])]")
add("suffix", "Append an ellipsis to truncated words, with the ellipsis included in the width k.",
    "A truncated caption takes up one column more than it should.",
    "return [a[:k]+'…' if len(a)>k else a for a in x]",
    "return [a[:k-1]+'…' if len(a)>k else a for a in x]",
    "return [a if len(a)<=k else ''.join(list(a)[:k-1]+['…']) for a in x]")
add("spaces", "Join parts with one space and collapse every whitespace run, including tabs and newlines.",
    "Replacing one pair of ASCII spaces misses both longer runs and tabs.",
    "return ' '.join(x).strip().replace('  ',' ')",
    "return ' '.join(' '.join(x).split())",
    "import re\nreturn re.sub(r'\\s+',' ',' '.join(x)).strip()")
add("fold", "Count how many distinct words the indexer sees with Unicode case folding. Spaces are significant.",
    "Lowercasing alone misses spellings equivalent under a complete case fold.",
    "return len(set(a.lower() for a in x))",
    "return len(set(a.casefold() for a in x))",
    "from collections import Counter\nreturn len(Counter(map(str.casefold,x)))")
add("buckets", "Make an anagram index with one group per sorted spelling. Remove edge spaces and case fold before grouping.",
    "Sorting the original spelling distinguishes equivalent case variants.",
    "d={}\nfor a in x: d.setdefault(''.join(sorted(a)),[]).append(a)\nreturn list(d.values())",
    "d={}\nfor a in x: d.setdefault(''.join(sorted(a.strip().casefold())),[]).append(a)\nreturn list(d.values())",
    "from collections import Counter\nout = []\nfor a in x:\n    for q in out:\n        if Counter(a.strip().casefold())==Counter(q[0].strip().casefold()):\n            q.append(a)\n            break\n    else: out.append([a])\nreturn out")
add("joiner", "Quote every field for a comma-delimited export. Double a literal quote inside a field.",
    "The output wraps fields in quotes but leaves embedded quotes alone.",
    """return ','.join('"'+a+'"' for a in x)""",
    """return ','.join('"'+a.replace('"','""')+'"' for a in x)""",
    "import csv,io\nf=io.StringIO()\ncsv.writer(f,quoting=csv.QUOTE_ALL,lineterminator='').writerow(x)\nreturn f.getvalue()")
add("layout", "Right-align each word to k characters. Allow words wider than the column to extend naturally.",
    "The manual width calculation clips long words.",
    "return [a[:k].rjust(k) for a in x]",
    "return [a.rjust(k) for a in x]",
    "return [' ' * max(0,k-len(a)) + a for a in x]")
add("bigrams", "List adjacent word pairs in their original order. The last word does not lead into the first one.",
    "An extra wraparound pair appears at the end.",
    "return list(zip(x,x[1:]+x[:1]))",
    "return list(zip(x,x[1:]))",
    "return [(x[i-1],x[i]) for i in range(1,len(x))]")
add("tally", "Return the index of the first occurrence of the longest trimmed caption.",
    "Looking for the maximum pair breaks ties in favor of the latest position.",
    "return max((len(a.strip()),i) for i,a in enumerate(x))[1]",
    "return max(range(len(x)),key=lambda i:len(x[i].strip()))",
    "sizes=[len(a.strip()) for a in x]\nreturn sizes.index(max(sizes))")

PROJECT = "meadow"
add("hours", "Turn elapsed minutes into whole hours and remaining minutes. Keep the remainder in the range 0 through 59 for offsets before dawn.",
    "Rounding the hour instead of flooring it corrupts timestamps after the half hour.",
    "return [(round(a/60),a%60) for a in x]",
    "return [divmod(a,60) for a in x]",
    "return [(a//60,a-60*(a//60)) for a in x]")
add("bearings", "Normalize all compass readings to the half-open range from zero up to 360 degrees.",
    "Taking absolute values reflects westward bearings across north.",
    "return [abs(a)%360 for a in x]",
    "return [a%360 for a in x]",
    "out=[]\nfor a in x:\n    while a<0: a+=360\n    while a>=360: a-=360\n    out.append(a)\nreturn out")
add("turn", "Find the smaller unsigned angle between consecutive headings, including across north.",
    "The raw separation can exceed half a turn around the compass.",
    "return [abs(b-a) for a,b in zip(x,x[1:])]",
    "return [abs((b-a+180)%360-180) for a,b in zip(x,x[1:])]",
    "return [min((a-b)%360,(b-a)%360) for a,b in zip(x,x[1:])]")
add("ascent", "Measure total ascent along a trail without subtracting descents.",
    "The difference between endpoints only measures net height change.",
    "return x[-1]-x[0]",
    "return sum(max(0,b-a) for a,b in zip(x,x[1:]))",
    "return sum(x[i]-x[i-1] for i in range(1,len(x)) if x[i]>x[i-1])")
add("capacity", "Divide each nonnegative seed count into trays that each hold k seeds. Include a partially filled tray.",
    "The estimate used ordinary floor division on the final tray.",
    "return [abs(a)//k for a in x]",
    "return [(abs(a)+k-1)//k for a in x]",
    "import math\nreturn [math.ceil(abs(a)/k) for a in x]")
add("waypoints", "Sort waypoints by their distance from a zero marker. Preserve the input order of points tied in distance.",
    "A secondary coordinate sort changes the order of equidistant samples.",
    "return sorted(x,key=lambda a:(abs(a),a))",
    "return sorted(x,key=abs)",
    "return [a for d,i,a in sorted((abs(a),i,a) for i,a in enumerate(x))]")
add("sprouts", "Report the first day the cumulative count reaches k. The day numbering begins at one and the answer can be absent.",
    "The threshold comparison requires the count to exceed the goal.",
    "s=0\nfor i,a in enumerate(x,1):\n    s+=a\n    if s>k: return i",
    "s=0\nfor i,a in enumerate(x,1):\n    s+=a\n    if s>=k: return i",
    "return next((i for i in range(1,len(x)+1) if sum(x[:i])>=k),None)")
add("periodic", "Label each observation with its day in a repeating k-day sampling cycle. Both endpoints of a cycle use one-based day numbers.",
    "The last day of every cycle receives zero.",
    "return [a%k for a in x]",
    "return [(a-1)%k+1 for a in x]",
    "return [a%k or k for a in x]")
add("valleys", "Measure how far each reading sits below the highest elevation reached so far, including the current point.",
    "The existing survey uses the highest point of the entire trail, including its future.",
    "return [max(x)-a for a in x]",
    "from itertools import accumulate\nreturn [m-a for m,a in zip(accumulate(x,max),x)]",
    "return [max(x[:i+1])-a for i,a in enumerate(x)]")
add("markers", "Return the first location of each marked elevation as a list of position and elevation pairs in traversal order.",
    "Overwriting the dictionary for each reading keeps the last position rather than the first.",
    "d={a:i for i,a in enumerate(x)}\nreturn [(i,a) for a,i in d.items()]",
    "d={}\nfor i,a in enumerate(x): d.setdefault(a,i)\nreturn [(i,a) for a,i in d.items()]",
    "return [(i,a) for i,a in enumerate(x) if a not in x[:i]]")
add("compost", "Calculate the trimmed mean after dropping one minimum and one maximum harvest. For fewer than three readings use every reading.",
    "Filtering by value removes all instances of both extrema.",
    "z=[a for a in x if min(x)<a<max(x)] or x\nreturn sum(z)/len(z)",
    "z = sorted(x)[1:-1] if len(x)>2 else x\nreturn sum(z)/len(z)",
    "from statistics import mean\nz=x.copy()\nif len(z)>2:\n    z.remove(min(z))\n    z.remove(max(z))\nreturn mean(z)")
add("histogram", "Count all observations assigned to each of k sectors. Include sectors with no readings.",
    "Returning only occupied sectors makes the chart lose alignment.",
    "from collections import Counter\nd=Counter(a%k for a in x)\nreturn [d[i] for i in sorted(d)]",
    "from collections import Counter\nd=Counter(a%k for a in x)\nreturn [d[i] for i in range(k)]",
    "return [sum(a%k==i for a in x) for i in range(k)]")
