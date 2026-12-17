using Microsoft.ML.OnnxRuntime;
using OpenCvSharp;
using RapidOcrNet;
using SkiaSharp;

namespace PaddleOcrPort;
using System.Text.RegularExpressions;

public sealed class RapidOcrBackend : IOcrBackend, IDisposable
{
    public record LangModels(string RecPath, string KeysPath);

    /// <summary>Options chosen to mirror your Python PaddleOCR(...) call.
    /// Property names come from RapidOcrNet's docs; if one fails to compile, check it with IntelliSense.</summary>
    public static RapidOcrOptions PythonLikeOptions => RapidOcrOptions.PythonCompat with
    {
        Padding = 0,            // Python adds no white border
        ImgResize = 0,          // use the short-side rule below instead of a long-side cap
        LimitSideLen = 64,      // PaddleOCR v5: upscale if the short side is < 64
        MaxSideLen = 2000,      // PaddleOCR uses 4000; raise it once memory is fine
        DoAngle = false,        // use_textline_orientation=False
        TextScore = 0f,         // no extra filtering: PaddleOcr.cs applies MIN_CONF itself
        BoxScoreThresh = 0.6f,  // PaddleOCR v5 defaults
        BoxThresh = 0.3f,
        UnClipRatio = 1.5f
    };

    public record Engine(RapidOcr Ocr, object Lock);

    readonly Dictionary<string, Engine> _engines = new();
    readonly RapidOcrOptions _options;

    public RapidOcrBackend(string detPath,
                           Dictionary<string, LangModels> langs,
                           RapidOcrOptions? options = null, int numThreads = 0,
                           Action<SessionOptions>? configureSession = null)
    {
        _options = options ?? PythonLikeOptions;

        // The angle classifier is disabled (DoAngle = false), but InitModels still needs a file path.
        // The NuGet package copies this file next to the built binary, so no setup is needed.
        string clsPath = Path.Combine(AppContext.BaseDirectory, "models", "v5",
                                      "ch_PP-LCNet_x0_25_textline_ori_cls_mobile.onnx");
        foreach (var (lang, m) in langs)
        {
            var ocr = new RapidOcr();
            using var so = RapidOcr.GetDefaultSessionOptions(numThreads);
            so.EnableMemoryPattern = false;   // avoids growing memory when every call has a new image size
            so.EnableCpuMemArena = false;
            configureSession?.Invoke(so);     // e.g. so => so.AppendExecutionProvider_CUDA(cuda)
            ocr.InitModels(detPath, clsPath, m.RecPath, m.KeysPath, so);
            _engines[lang] = new Engine(ocr, new object());
        }
    }

    public List<Region> Run(Mat image, string lang)
    {
        var engine = _engines[lang];
        Cv2.ImEncode(".bmp", image, out var buffer);
        using var bmp = SKBitmap.Decode(buffer);
        if (bmp == null) return new List<Region>();

        OcrResult result;
        lock (engine.Lock) result = engine.Ocr.Detect(bmp, _options);

        var regions = new List<Region>();
        foreach (var block in result.TextBlocks)
{
    var p = block.BoxPoints;

    if (p == null || p.Length == 0 ||
        string.IsNullOrWhiteSpace(block.Text))
        continue;

    double conf = block.CharScores != null && block.CharScores.Any()
        ? block.CharScores.Average()
        : 0.0;

    string text = lang == "ar"
        ? VisualToLogical(block.Text)
        : block.Text;

    if (string.IsNullOrWhiteSpace(text))
        continue;

    regions.Add(new Region
    {
        Text = text,
        Conf = conf,
        X1 = (int)p.Min(q => q.X),
        Y1 = (int)p.Min(q => q.Y),
        X2 = (int)p.Max(q => q.X),
        Y2 = (int)p.Max(q => q.Y)
    });
}
        return regions;
    }

    public void Dispose()
    {
        foreach (var e in _engines.Values) e.Ocr.Dispose();
        _engines.Clear();
    }

    static readonly Regex VisualRun = new(
    @"\+?[a-zA-Z0-9\u0660-\u0669](?:(?:[a-zA-Z0-9\u0660-\u0669:*./,%+\-]|(?<=[a-zA-Z]) (?=[a-zA-Z]))*[a-zA-Z0-9\u0660-\u0669%])?|[\uD800-\uDBFF][\uDC00-\uDFFF]|.",
    RegexOptions.Singleline);

static string VisualToLogical(string s)
{
    if (!Regex.IsMatch(s, @"[\u0600-\u06FF]"))
        return s;

    const string from = "()[]<>{}";
    const string to = ")(][><}{";

    return string.Concat(
        VisualRun.Matches(s).Reverse().Select(m =>
        {
            int i = m.Length == 1
                ? from.IndexOf(m.Value[0])
                : -1;

            return i >= 0 ? to[i].ToString() : m.Value;
        }));
}

}