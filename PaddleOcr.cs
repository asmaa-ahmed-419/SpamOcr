// C# port of paddle_ocr.py
// NuGet: OpenCvSharp4 + a runtime package (OpenCvSharp4.runtime.win / .ubuntu.22.04 ...)
using System.Text;
using System.Text.RegularExpressions;
using OpenCvSharp;

namespace PaddleOcrPort;

// ---------------------------------------------------------------- types
public class Box{
    public int X1, Y1, X2, Y2;
    public int Width => X2 - X1;
    public int Height => Y2 - Y1;
    public double Cx => (X1 + X2) / 2.0;
}

public class Region : Box{
    public string Text = "";
    public double Conf;
    public bool Token;
    public Region Copy() => (Region)MemberwiseClone();
}

public class LayoutBlock
{
    public int BlockId;
    public List<Region> Regions = new();
    public Box Bounds = new();
    public string Text = "";
}

public class LayoutSection{
    public int SectionId;
    public List<LayoutBlock> Blocks = new();
}

/// <summary>One OCR run on one image. Must return axis-aligned boxes, text and confidence (0..1).
/// "lang" is "ar" or "fr" (Arabic / Latin recognition model).</summary>
public interface IOcrBackend{
    List<Region> Run(Mat image, string lang);
}

// ---------------------------------------------------------------- port
public static class PaddleOcr{
    // settings
    public static double MinConf = 0.4;
    public static double[] Scales = { 1.5, 1.0, 0.5};
    public static int SmallHeight = 28;
    public static double RereadConf = 0.85;
    public static double SpanWidthRatio = 0.72;
    public static double SectionGapFactor = 5.5;

    const string Latin = "A-Za-z\u00C0-\u00D6\u00D8-\u00F6\u00F8-\u024F";
    static readonly Regex ArabicRe = new("[\u0600-\u06FF]");
    static readonly Regex DigitRe = new(@"\d");
    static readonly Regex LatinLetterRe = new($"[{Latin}]");
    static readonly Regex LatinOrDigitRunRe = new($"[{Latin}0-9]+");
    static readonly Regex LetterRe = new($"[{Latin}\u0600-\u06FF]");
    static readonly Regex WsRe = new(@"\s+");
    static readonly Regex TrailingNumRe = new(@"[:.,\d]+$");
    static readonly Regex ColonDigitRe = new(@"[:\d]");
    static readonly Regex FixNumRe = new(@"(?<=\d)O|O(?=[.,]?\d)");
    static readonly Regex SingleArLetterRe = new("^[\u0621-\u064A]$");

    /// <summary>Set this once at startup.</summary>
    public static IOcrBackend Backend { get; set; } = null!;

    // ---------------------------------------------------------------- basic helpers
    static bool HasArabic(string t) => ArabicRe.IsMatch(t);
    static bool HasDigit(string t) => DigitRe.IsMatch(t);
    static int XGap(Box a, Box b) => Math.Max(0, Math.Max(a.X1 - b.X2, b.X1 - a.X2));
    static int YGap(Box a, Box b) => Math.Max(0, Math.Max(a.Y1 - b.Y2, b.Y1 - a.Y2));
    static string[] Split(string s) => s.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);

    static bool IsRtl(string text) =>
        ArabicRe.Matches(text).Count > LatinLetterRe.Matches(text).Count;

    /// <summary>Share of box a that is covered by box b.</summary>
    static double OverlapRatio(Box a, Box b)
    {
        double ix = Math.Max(0, Math.Min(a.X2, b.X2) - Math.Max(a.X1, b.X1));
        double iy = Math.Max(0, Math.Min(a.Y2, b.Y2) - Math.Max(a.Y1, b.Y1));
        return ix * iy / Math.Max(1.0, (double)a.Width * a.Height);
    }

    public static Mat LoadImage(string path)
    {
        var m = Cv2.ImRead(path);
        if (m.Empty()) throw new FileNotFoundException($"Cannot read image: {path}");
        return m;
    }

    static (Mat img, double scale) ResizeImage(Mat image, double scale, int maxSide = 3900)
    {
        scale = Math.Min(scale, (double)maxSide / Math.Max(image.Rows, image.Cols));
        if (scale == 1) return (image, 1.0);
        var dst = new Mat();
        Cv2.Resize(image, dst, new Size(0, 0), scale, scale,
                   scale < 1 ? InterpolationFlags.Area : InterpolationFlags.Cubic);
        return (dst, scale);
    }

    static Mat CropBox(Mat image, Box box, int pad)
    {
        int h = image.Rows, w = image.Cols;
        int y1 = Math.Max(0, box.Y1 - pad), y2 = Math.Min(h, box.Y2 + pad);
        int x1 = Math.Max(0, box.X1 - pad), x2 = Math.Min(w, box.X2 + pad);
        if (x2 <= x1 || y2 <= y1) return new Mat();
        using var view = new Mat(image, new Rect(x1, y1, x2 - x1, y2 - y1));
        return view.Clone();
    }   

    static Mat Upscale(Mat crop, double f)
    {
        var dst = new Mat();
        Cv2.Resize(crop, dst, new Size(0, 0), f, f, InterpolationFlags.Cubic);
        return dst;
    }

    // ---------------------------------------------------------------- OCR
    static List<Region> OcrRegions(Mat image, string lang) =>
        Backend.Run(image, lang)
               .Select(r => { r.Text = (r.Text ?? "").Trim(); return r; })
               .Where(r => r.Text.Length > 0 && r.Conf >= MinConf)
               .ToList();

    static List<Region> OcrMultiscale(Mat image, string lang)
    {
        var found = new List<Region>();
        foreach (var s0 in Scales)
        {
            var (img, s) = ResizeImage(image, s0);
            var fresh = new List<Region>();
            foreach (var r in OcrRegions(img, lang))
            {
                r.X1 = (int)(r.X1 / s); r.Y1 = (int)(r.Y1 / s);
                r.X2 = (int)(r.X2 / s); r.Y2 = (int)(r.Y2 / s);
                // skip a box that repeats earlier text OR swallows an earlier, smaller box
                if (found.All(f => OverlapRatio(r, f) < 0.3 && OverlapRatio(f, r) < 0.6))
                    fresh.Add(r);
            }
            found.AddRange(fresh);
            if (!ReferenceEquals(img, image)) img.Dispose();
        }
        return found;
    }

    // ---------------------------------------------------------------- Arabic + Latin combine
    static string RemoveLatin(string text)
    {
        text = LatinOrDigitRunRe.Replace(text, " ");
        text = WsRe.Replace(text, " ");
        return text.Trim(' ', ':', '-', '|');
    }

    static List<Region> PlaceTokens(Region region, List<string> tokens)
    {
        string text = region.Text;
        int width = region.X2 - region.X1, pos = 0;
        var output = new List<Region>();
        foreach (var t in tokens)
        {
            int start = text.IndexOf(t, pos, StringComparison.Ordinal);
            if (start < 0) continue;
            pos = start + t.Length;
            int x1 = region.X1 + (int)((double)width * start / text.Length);
            int x2 = region.X1 + (int)((double)width * pos / text.Length);
            var n = region.Copy();
            n.Text = t; n.X1 = x1; n.X2 = Math.Max(x2, x1 + 1); n.Token = true;
            output.Add(n);
        }
        return output;
    }

    static List<Region> CombinePasses(List<Region> arRegions, List<Region> latRegions)
    {
        var keep = arRegions.Where(r => HasArabic(r.Text)).Select(r => r.Copy()).ToList();
        var arabicBoxes = new List<Region>(keep);   // same objects, edits show up in keep
        foreach (var r in latRegions)
        {
            if (HasArabic(r.Text)) continue;
            var covering = arabicBoxes.Where(a => OverlapRatio(r, a) > 0.3).ToList();
            if (covering.Count == 0) { keep.Add(r.Copy()); continue; }

            var tokens = Split(r.Text).Where(t =>
                    (HasDigit(t) && r.Conf >= 0.6) ||
                    (r.Conf >= 0.7 && LatinLetterRe.Matches(t).Count >= 3)).ToList();
            if (tokens.Count > 0)
            {
                keep.AddRange(PlaceTokens(r, tokens));
                foreach (var a in covering)
                {
                    var cleaned = RemoveLatin(a.Text);
                    a.Text = cleaned.Length > 0 ? cleaned : a.Text;
                }
            }
        }
        return keep;
    }

    // ---------------------------------------------------------------- re-reading weak / tiny text
    static bool NearTight(Region a, Region b)
    {
        double h = Math.Min(a.Height, b.Height);
        return XGap(a, b) <= 0.6 * h && YGap(a, b) <= 0.3 * h;
    }

    static Box UnionBox(List<Region> g) => new()
    {
        X1 = g.Min(r => r.X1), Y1 = g.Min(r => r.Y1),
        X2 = g.Max(r => r.X2), Y2 = g.Max(r => r.Y2)
    };

    static (string text, double conf) ReadCrop(Mat crop)
    {
        var regions = CombinePasses(OcrRegions(crop, "ar"), OcrRegions(crop, "fr"));
        if (regions.Count == 0) return ("", 0.0);
        string text = LayoutText(regions).Replace("\n", " ").Trim();
        return (text, regions.Average(r => r.Conf));
    }

    static (string text, double conf) BestReading(Mat crop, double[] scales)
    {
        string bestText = ""; double bestConf = 0.0;
        foreach (var s in scales)
        {
            if (crop.Empty() || Math.Max(crop.Rows, crop.Cols) * s > 3900) continue;
            using var big = Upscale(crop, s);
            var (text, conf) = ReadCrop(big);
            if (text.Length > 0 && conf > bestConf) { bestText = text; bestConf = conf; }
        }
        return (bestText, bestConf);
    }

    static List<Region> RereadSmall(Mat image, List<Region> regions, double[]? scales = null, int pad = 8)
    {
        scales ??= new[] { 3.0, 4.0 };
        var small = regions.Where(r => r.Height < SmallHeight).ToList();
        var output = regions.Where(r => r.Height >= SmallHeight).ToList();
        foreach (var group in MakeBlocks(small, NearTight))
        {
            var box = UnionBox(group);
            using var crop = CropBox(image, box, pad);
            var (text, conf) = BestReading(crop, scales);
            double oldConf = group.Average(r => r.Conf);
            int longest = group.Max(r => r.Text.Length);
            bool accept = group.Count == 1
                ? text.Length > 0 && conf > oldConf && text.Length >= 0.6 * longest
                : text.Length > 0 && conf >= 0.5 && text.Length >= 0.6 * longest;
            if (accept)
                output.Add(new Region { X1 = box.X1, Y1 = box.Y1, X2 = box.X2, Y2 = box.Y2, Text = text, Conf = conf });
            else
                output.AddRange(group);
        }
        return output;
    }

    static List<Region> RereadWeak(Mat image, List<Region> regions, double[]? scales = null, int pad = 6)
    {
        scales ??= new[] { 3.0, 4.0 };
        foreach (var r in regions)
        {
            if (r.Height < SmallHeight || r.Conf >= RereadConf || r.Token) continue;
            using var crop = CropBox(image, r, pad);
            var (text, conf) = BestReading(crop, scales);
            if (text.Length > 0 && conf > r.Conf && text.Length >= 0.6 * r.Text.Length
                && SeqRatio(text, r.Text) >= 0.5)
            {
                r.Text = text; r.Conf = conf;
            }
        }
        return regions;
    }

    /// <summary>Arabic line ending with a leftover like ':59' -> read the left end again with the Latin model.</summary>
    static List<Region> RescueNumbers(Mat image, List<Region> regions)
    {
        foreach (var r in regions)
        {
            if (r.Token || !HasArabic(r.Text)) continue;
            var m = TrailingNumRe.Match(r.Text.Trim());
            if (!m.Success || !ColonDigitRe.IsMatch(m.Value)) continue;
            string remnant = m.Value;
            double frac = Math.Min(1.0, 3.0 * remnant.Length / r.Text.Length + 0.05);
            var box = new Box { X1 = r.X1, Y1 = r.Y1, X2 = r.X1 + (int)((r.X2 - r.X1) * frac), Y2 = r.Y2 };
            using var crop = CropBox(image, box, 8);
            if (crop.Empty()) continue;
            using var big = Upscale(crop, 4);
            var found = OcrRegions(big, "fr").SelectMany(reg => Split(reg.Text)).Where(HasDigit).ToList();
            if (found.Count > 0)
            {
                string t = r.Text.Trim();
                r.Text = t[..^remnant.Length].TrimEnd() + " " + string.Join(" ", found);
            }
        }
        return regions;
    }

    // ---------------------------------------------------------------- duplicates + junk
    static List<Region> DropCovered(List<Region> regions)
    {
        var keep = new List<Region>();
        for (int i = 0; i < regions.Count; i++)
        {
            var a = regions[i];
            if (a.Token) { keep.Add(a); continue; }
            bool duplicate = false;
            for (int j = 0; j < regions.Count; j++)
            {
                var b = regions[j];
                if (i == j || b.Token || OverlapRatio(a, b) < 0.6) continue;
                if (OverlapRatio(b, a) >= 0.6)
                    duplicate = b.Conf > a.Conf || (b.Conf == a.Conf && j < i);
                else
                    duplicate = true;
                if (duplicate) break;
            }
            if (!duplicate) keep.Add(a);
        }
        return keep;
    }

    static List<Region> DropDuplicates(List<Region> regions)
    {
        var keep = new List<Region>();
        for (int i = 0; i < regions.Count; i++)
        {
            var a = regions[i];
            var words = new HashSet<string>(Split(a.Text));
            bool duplicate = false;
            for (int j = 0; j < regions.Count; j++)
            {
                if (i == j || OverlapRatio(a, regions[j]) < 0.5) continue;
                var bWords = new HashSet<string>(Split(regions[j].Text));
                if (words.IsSubsetOf(bWords) && (words.IsProperSubsetOf(bWords) || j < i))
                { duplicate = true; break; }
            }
            if (!duplicate) keep.Add(a);
        }
        return keep;
    }

    static string FixNumbers(string text) => FixNumRe.Replace(text, "0");

    static List<Region> CleanRegions(List<Region> regions)
    {
        var output = new List<Region>();
        foreach (var r in regions)
        {
            string text = FixNumbers(r.Text);
            text = string.Join(" ", Split(text).Where(t => !SingleArLetterRe.IsMatch(t)));
            int letters = LetterRe.Matches(text).Count;
            int w = r.X2 - r.X1, h = r.Y2 - r.Y1;
            bool digit = HasDigit(text);
            if (text.Length == 0) continue;
            if (letters == 0 && !digit) continue;
            if (letters <= 1 && !digit) continue;
            double aspect = (double)w / Math.Max(h, 1);
            if (aspect >= 0.8 && aspect <= 1.2 && text.Length <= 2 && !digit) continue;
            if (letters <= 3 && r.Conf < 0.7 && !digit) continue;
            var n = r.Copy(); n.Text = text;
            output.Add(n);
        }
        return output;
    }

    // ---------------------------------------------------------------- reading order (flat)
    static bool Near(Region a, Region b)
    {
        double h = Math.Min(a.Height, b.Height);
        return XGap(a, b) <= 1.0 * h && YGap(a, b) <= 0.7 * h;
    }

    static List<List<Region>> MakeBlocks(List<Region> regions, Func<Region, Region, bool>? nearFn = null)
    {
        nearFn ??= Near;
        var blocks = new List<List<Region>>();
        var seen = new HashSet<int>();
        for (int i = 0; i < regions.Count; i++)
        {
            if (seen.Contains(i)) continue;
            seen.Add(i);
            var stack = new Stack<int>(); stack.Push(i);
            var block = new List<Region>();
            while (stack.Count > 0)
            {
                int k = stack.Pop();
                block.Add(regions[k]);
                for (int j = 0; j < regions.Count; j++)
                    if (!seen.Contains(j) && nearFn(regions[k], regions[j]))
                    { seen.Add(j); stack.Push(j); }
            }
            blocks.Add(block);
        }
        return blocks;
    }

    static bool SameRow(Box a, Box b)
    {
        int overlap = Math.Min(a.Y2, b.Y2) - Math.Max(a.Y1, b.Y1);
        return overlap > 0.5 * Math.Min(a.Height, b.Height);
    }

    static List<Region> OrderRow(List<Region> row)
    {
        bool rtl = IsRtl(string.Join(" ", row.Select(r => r.Text)));
        return (rtl ? row.OrderByDescending(r => r.Cx) : row.OrderBy(r => r.Cx)).ToList();
    }

    static string BlockText(List<Region> block)
    {
        var rows = new List<List<Region>>();
        foreach (var r in block.OrderBy(r => (r.Y1 + r.Y2) / 2.0))
        {
            var row = rows.FirstOrDefault(rw => rw.Any(m => SameRow(r, m)));
            if (row != null) row.Add(r); else rows.Add(new List<Region> { r });
        }
        var sorted = rows.OrderBy(rw => rw.Min(r => r.Y1));
        return string.Join("\n", sorted.Select(rw => string.Join(" ", OrderRow(rw).Select(r => r.Text))));
    }

    class Item : Box { public string Text = ""; }

    static List<T> StableSort<T>(List<T> items, Func<T, T, int> cmp)
    {
        // binary insertion sort, like Python's sort for short lists (comparator may be non-transitive)
        var a = new List<T>();
        foreach (var pivot in items)
        {
            int l = 0, r = a.Count;
            while (l < r)
            {
                int p = (l + r) / 2;
                if (cmp(pivot, a[p]) < 0) r = p; else l = p + 1;
            }
            a.Insert(l, pivot);
        }
        return a;
    }

    public static string LayoutText(List<Region> regions)
    {
        if (regions.Count == 0) return "";
        var items = MakeBlocks(regions).Select(b =>
        {
            var bb = BlockBounds(b);
            return new Item { X1 = bb.X1, Y1 = bb.Y1, X2 = bb.X2, Y2 = bb.Y2, Text = BlockText(b) };
        }).ToList();

        int Compare(Item a, Item b)
        {
            if (Math.Abs(a.Y1 - b.Y1) > 0.5 * Math.Min(a.Height, b.Height))
                return a.Y1 < b.Y1 ? -1 : 1;
            if (IsRtl(a.Text + " " + b.Text))
                return a.Cx > b.Cx ? -1 : 1;
            return a.Cx < b.Cx ? -1 : 1;
        }

        return string.Join("\n\n", StableSort(items, Compare).Select(i => i.Text));
    }

    // ---------------------------------------------------------------- structured layout
    public static Box BlockBounds(List<Region> block) => new()
    {
        X1 = block.Min(r => r.X1), Y1 = block.Min(r => r.Y1),
        X2 = block.Max(r => r.X2), Y2 = block.Max(r => r.Y2)
    };

    static List<List<Region>> MakeLayoutBlocks(List<Region> regions, int imageWidth)
    {
        var spanning = regions.Where(r => r.Width >= imageWidth * SpanWidthRatio)
                              .Select(r => new List<Region> { r }).ToList();
        var normal = regions.Where(r => r.Width < imageWidth * SpanWidthRatio).ToList();
        var blocks = MakeBlocks(normal);
        blocks.AddRange(spanning);
        return blocks;
    }

    static double Median(List<double> v)
    {
        var s = v.OrderBy(x => x).ToList();
        int n = s.Count;
        return n % 2 == 1 ? s[n / 2] : (s[n / 2 - 1] + s[n / 2]) / 2.0;
    }

    static List<List<List<Region>>> GroupIntoSections(List<List<Region>> blocks)
    {
        var sections = new List<List<List<Region>>>();
        if (blocks.Count == 0) return sections;
        var all = blocks.SelectMany(b => b).ToList();
        double maxGap = Math.Max(60, Median(all.Select(r => (double)r.Height).ToList()) * SectionGapFactor);

        var current = new List<List<Region>>();
        int? bottom = null;
        foreach (var block in blocks.OrderBy(b => BlockBounds(b).Y1))
        {
            var b = BlockBounds(block);
            if (current.Count > 0 && b.Y1 - bottom!.Value > maxGap)
            {
                sections.Add(current);
                current = new List<List<Region>>();
                bottom = null;
            }
            current.Add(block);
            bottom = bottom == null ? b.Y2 : Math.Max(bottom.Value, b.Y2);
        }
        if (current.Count > 0) sections.Add(current);
        return sections;
    }

    class Row { public Box Bounds = new(); public List<List<Region>> Blocks = new(); }

    static List<List<Region>> OrderSectionBlocks(List<List<Region>> blocks)
    {
        var rows = new List<Row>();
        foreach (var block in blocks.OrderBy(b => BlockBounds(b).Y1).ThenBy(b => BlockBounds(b).X1))
        {
            var b = BlockBounds(block);
            var row = rows.FirstOrDefault(rw => SameRow(b, rw.Bounds));
            if (row != null)
            {
                row.Blocks.Add(block);
                row.Bounds = new Box
                {
                    X1 = Math.Min(row.Bounds.X1, b.X1), Y1 = Math.Min(row.Bounds.Y1, b.Y1),
                    X2 = Math.Max(row.Bounds.X2, b.X2), Y2 = Math.Max(row.Bounds.Y2, b.Y2)
                };
            }
            else rows.Add(new Row { Bounds = b, Blocks = new List<List<Region>> { block } });
        }

        var result = new List<List<Region>>();
        foreach (var row in rows.OrderBy(r => r.Bounds.Y1))
        {
            bool rtl = IsRtl(string.Join(" ", row.Blocks.SelectMany(b => b).Select(r => r.Text)));
            result.AddRange(rtl
                ? row.Blocks.OrderByDescending(b => BlockBounds(b).X1)
                : row.Blocks.OrderBy(b => BlockBounds(b).X1));
        }
        return result;
    }

    public static List<LayoutSection> BuildLayout(List<Region> regions, int imageWidth)
    {
        var layout = new List<LayoutSection>();
        int sectionId = 0;
        foreach (var section in GroupIntoSections(MakeLayoutBlocks(regions, imageWidth)))
        {
            var ls = new LayoutSection { SectionId = sectionId++ };
            int blockId = 0;
            foreach (var block in OrderSectionBlocks(section))
                ls.Blocks.Add(new LayoutBlock
                {
                    BlockId = blockId++, Regions = block,
                    Bounds = BlockBounds(block), Text = BlockText(block)
                });
            layout.Add(ls);
        }
        return layout;
    }

    public static string LayoutToText(List<LayoutSection> layout)
    {
        var sections = new List<string>();
        foreach (var s in layout)
        {
            var texts = s.Blocks.Where(b => b.Text.Trim().Length > 0).Select(b => b.Text).ToList();
            if (texts.Count > 0) sections.Add(string.Join("\n", texts));
        }
        return string.Join("\n\n", sections);
    }

    // ---------------------------------------------------------------- difflib.SequenceMatcher.ratio()
    static double SeqRatio(string a, string b)
    {
        if (a.Length + b.Length == 0) return 1.0;
        return 2.0 * Matching(a, 0, a.Length, b, 0, b.Length) / (a.Length + b.Length);
    }

    static int Matching(string a, int alo, int ahi, string b, int blo, int bhi)
    {
        if (alo >= ahi || blo >= bhi) return 0;
        int bestI = alo, bestJ = blo, bestK = 0;
        var prev = new int[bhi - blo + 1];
        for (int i = alo; i < ahi; i++)
        {
            var cur = new int[bhi - blo + 1];
            for (int j = blo; j < bhi; j++)
            {
                if (a[i] != b[j]) continue;
                int k = prev[j - blo] + 1;
                cur[j - blo + 1] = k;
                if (k > bestK) { bestK = k; bestI = i - k + 1; bestJ = j - k + 1; }
            }
            prev = cur;
        }
        if (bestK == 0) return 0;
        return bestK
             + Matching(a, alo, bestI, b, blo, bestJ)
             + Matching(a, bestI + bestK, ahi, b, bestJ + bestK, bhi);
    }

    // ---------------------------------------------------------------- public functions
    public static List<Region> ExtractRegions(Mat image)
    {
        var regions = CombinePasses(OcrMultiscale(image, "ar"), OcrMultiscale(image, "fr"));
        regions = RereadSmall(image, regions);
        regions = RereadWeak(image, regions);
        regions = RescueNumbers(image, regions);
        return CleanRegions(DropDuplicates(DropCovered(regions)));
    }

    /// <summary>Image -> extracted text (same as paddle_extract_merged in Python).</summary>
    public static string PaddleExtractMerged(Mat image) => LayoutText(ExtractRegions(image));

    public static string PaddleExtractMerged(string imagePath)
    {
        using var img = LoadImage(imagePath);
        return PaddleExtractMerged(img);
    }
}