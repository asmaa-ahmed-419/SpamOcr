// Pure C# PP-OCR backend using ONNX Runtime + OpenCvSharp (works on Linux).
// NuGet: Microsoft.ML.OnnxRuntime, OpenCvSharp4, OpenCvSharp4.runtime.<your platform>
using System.Runtime.InteropServices;
using System.Text;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using OpenCvSharp;
using System.Text.RegularExpressions; 
namespace PaddleOcrPort;

public sealed class OnnxOcrBackend : IOcrBackend, IDisposable
{
    public record RecModel(string OnnxPath, string DictPath);

    // detection settings (PaddleOCR defaults)
    public double DetThresh = 0.3, BoxThresh = 0.6, UnclipRatio = 1.5;
    public int DetLimitSide = 64;    
    public int DetMaxSide = 4000;    

    const int RecH = 48, RecBaseW = 320;
    static readonly float[] DetMean = { 0.485f, 0.456f, 0.406f };
    static readonly float[] DetStd = { 0.229f, 0.224f, 0.225f };

    class Rec { public InferenceSession Session = null!; public string Input = ""; public List<string> Chars = new(); }

    readonly InferenceSession _det;
    readonly string _detInput;
    readonly Dictionary<string, Rec> _rec = new();

    /// <param name="detOnnx">detection model, shared by both languages</param>
    /// <param name="recModels">"ar" and "fr" -> recognition model + character dictionary (one char per line)</param>
    public OnnxOcrBackend(string detOnnx, Dictionary<string, RecModel> recModels, SessionOptions? options = null)
    {
        options ??= new SessionOptions();
        _det = new InferenceSession(detOnnx, options);
        _detInput = _det.InputMetadata.Keys.First();
        foreach (var (lang, m) in recModels)
        {
            var s = new InferenceSession(m.OnnxPath, options);
            var chars = new List<string> { "" };                       // index 0 = CTC blank
            chars.AddRange(File.ReadAllLines(m.DictPath, Encoding.UTF8));
            _rec[lang] = new Rec { Session = s, Input = s.InputMetadata.Keys.First(), Chars = chars };
        }
    }

    // ------------------------------------------------------------ IOcrBackend
    public List<Region> Run(Mat image, string lang)
    {
        using var bgr = ToBgr(image);
        var rec = _rec[lang];
        var result = new List<Region>();
        foreach (var quad in Detect(bgr))
        {
            using var crop = CropQuad(bgr, quad);
            if (crop.Empty()) continue;
            var (text, score) = Recognize(rec, crop);
            if (lang == "ar") text = VisualToLogical(text); 
            if (string.IsNullOrWhiteSpace(text)) continue;
            result.Add(new Region
            {
                Text = text, Conf = score,
                X1 = (int)quad.Min(p => p.X), Y1 = (int)quad.Min(p => p.Y),
                X2 = (int)quad.Max(p => p.X), Y2 = (int)quad.Max(p => p.Y)
            });
        }
        return result;
    }

    static Mat ToBgr(Mat src)
    {
        var dst = new Mat();
        if (src.Channels() == 1) Cv2.CvtColor(src, dst, ColorConversionCodes.GRAY2BGR);
        else if (src.Channels() == 4) Cv2.CvtColor(src, dst, ColorConversionCodes.BGRA2BGR);
        else src.CopyTo(dst);
        return dst;
    }

    static float[] ToFloats(Mat m)
    {
        var arr = new float[(int)m.Total() * m.Channels()];
        Marshal.Copy(m.Data, arr, 0, arr.Length);
        return arr;
    }

    // ------------------------------------------------------------ detection (DB)
    List<Point2f[]> Detect(Mat bgr)
    {
        int h = bgr.Rows, w = bgr.Cols;
        double ratio = 1.0;
        if (Math.Min(h, w) < DetLimitSide) ratio = (double)DetLimitSide / Math.Min(h, w);
        if (Math.Max(h, w) * ratio > DetMaxSide) ratio = (double)DetMaxSide / Math.Max(h, w);
        int rh = Math.Max(32, (int)Math.Round(h * ratio / 32.0) * 32);
        int rw = Math.Max(32, (int)Math.Round(w * ratio / 32.0) * 32);

        using var resized = new Mat();
        Cv2.Resize(bgr, resized, new Size(rw, rh));
        using var f32 = new Mat();
        resized.ConvertTo(f32, MatType.CV_32FC3);
        var data = ToFloats(f32);
    
        var input = new DenseTensor<float>(new[] { 1, 3, rh, rw });
        var span = input.Buffer.Span;
        for (int y = 0; y < rh; y++)
            for (int x = 0; x < rw; x++)
                for (int c = 0; c < 3; c++)
                    span[c * rh * rw + y * rw + x] = (data[(y * rw + x) * 3 + c] / 255f - DetMean[c]) / DetStd[c];

        using var outputs = _det.Run(new[] { NamedOnnxValue.CreateFromTensor(_detInput, input) });
        var outT = outputs.First().AsTensor<float>();
        int oh = outT.Dimensions[2], ow = outT.Dimensions[3];
        var prob = outT.ToArray();

        using var pred = new Mat(oh, ow, MatType.CV_32FC1);
        Marshal.Copy(prob, 0, pred.Data, oh * ow);
        using var binF = new Mat();
        Cv2.Threshold(pred, binF, DetThresh, 255, ThresholdTypes.Binary);
        using var bin = new Mat();
        binF.ConvertTo(bin, MatType.CV_8UC1);

        Cv2.FindContours(bin, out Point[][] contours, out _, RetrievalModes.List, ContourApproximationModes.ApproxSimple);

        double sx = (double)w / ow, sy = (double)h / oh;
        var boxes = new List<Point2f[]>();
        foreach (var contour in contours.Take(1000))
        {
            if (contour.Length < 3) continue;
            var rect = Cv2.MinAreaRect(contour);
            if (Math.Min(rect.Size.Width, rect.Size.Height) < 3) continue;

            var pts = OrderPoints(rect.Points());
            if (BoxScore(pred, pts) < BoxThresh) continue;

            // unclip: grow the rectangle by d on every side
            double area = (double)rect.Size.Width * rect.Size.Height;
            double perimeter = 2.0 * (rect.Size.Width + rect.Size.Height);
            float d = (float)(area * UnclipRatio / perimeter);
            var grown = new RotatedRect(rect.Center,
                new Size2f(rect.Size.Width + 2 * d, rect.Size.Height + 2 * d), rect.Angle);
            if (Math.Min(grown.Size.Width, grown.Size.Height) < 5) continue;

            var q = OrderPoints(grown.Points());
            for (int i = 0; i < 4; i++)
                q[i] = new Point2f(
                    (float)Math.Clamp(q[i].X * sx, 0, w - 1),
                    (float)Math.Clamp(q[i].Y * sy, 0, h - 1));
            if (Dist(q[0], q[1]) <= 3 || Dist(q[0], q[3]) <= 3) continue;
            boxes.Add(q);
        }
        return SortBoxes(boxes);
    }

    static double BoxScore(Mat pred, Point2f[] box)
    {
        int H = pred.Rows, W = pred.Cols;
        int xmin = Math.Clamp((int)Math.Floor(box.Min(p => p.X)), 0, W - 1);
        int xmax = Math.Clamp((int)Math.Ceiling(box.Max(p => p.X)), 0, W - 1);
        int ymin = Math.Clamp((int)Math.Floor(box.Min(p => p.Y)), 0, H - 1);
        int ymax = Math.Clamp((int)Math.Ceiling(box.Max(p => p.Y)), 0, H - 1);
        if (xmax < xmin || ymax < ymin) return 0;
        int bw = xmax - xmin + 1, bh = ymax - ymin + 1;
        using var mask = new Mat(bh, bw, MatType.CV_8UC1, Scalar.All(0));
        var poly = box.Select(p => new Point((int)p.X - xmin, (int)p.Y - ymin)).ToArray();
        Cv2.FillPoly(mask, new[] { poly }, Scalar.All(1));
        using var roi = new Mat(pred, new Rect(xmin, ymin, bw, bh));
        return Cv2.Mean(roi, mask).Val0;
    }

    /// <summary>Returns points as top-left, top-right, bottom-right, bottom-left.</summary>
    static Point2f[] OrderPoints(Point2f[] p)
    {
        var s = p.OrderBy(q => q.X).ToArray();
        var left = s.Take(2).OrderBy(q => q.Y).ToArray();
        var right = s.Skip(2).OrderBy(q => q.Y).ToArray();
        return new[] { left[0], right[0], right[1], left[1] };
    }

    static List<Point2f[]> SortBoxes(List<Point2f[]> boxes)
    {
        var b = boxes.OrderBy(x => x[0].Y).ThenBy(x => x[0].X).ToList();
        for (int i = 0; i < b.Count - 1; i++)
            for (int j = i; j >= 0; j--)
                if (Math.Abs(b[j + 1][0].Y - b[j][0].Y) < 10 && b[j + 1][0].X < b[j][0].X)
                    (b[j], b[j + 1]) = (b[j + 1], b[j]);
                else break;
        return b;
    }

    static double Dist(Point2f a, Point2f b) => Math.Sqrt((a.X - b.X) * (a.X - b.X) + (a.Y - b.Y) * (a.Y - b.Y));

    static Mat CropQuad(Mat img, Point2f[] q)
    {
        int w = (int)Math.Max(Dist(q[0], q[1]), Dist(q[3], q[2]));
        int h = (int)Math.Max(Dist(q[0], q[3]), Dist(q[1], q[2]));
        if (w < 1 || h < 1) return new Mat();
        var dst = new[] { new Point2f(0, 0), new Point2f(w, 0), new Point2f(w, h), new Point2f(0, h) };
        using var M = Cv2.GetPerspectiveTransform(q, dst);
        var o = new Mat();
        Cv2.WarpPerspective(img, o, M, new Size(w, h), InterpolationFlags.Cubic, BorderTypes.Replicate);
        if ((double)h / w >= 1.5)
        {
            var r = new Mat();
            Cv2.Rotate(o, r, RotateFlags.Rotate90Counterclockwise);
            o.Dispose();
            return r;
        }
        return o;
    }

    // ------------------------------------------------------------ recognition (CTC)
    (string text, double score) Recognize(Rec rec, Mat crop)
    {
        double ratio = (double)crop.Cols / crop.Rows;
        int imgW = (int)(RecH * Math.Max((double)RecBaseW / RecH, ratio));
        int rw = Math.Min(imgW, (int)Math.Ceiling(RecH * ratio));

        using var resized = new Mat();
        Cv2.Resize(crop, resized, new Size(rw, RecH));
        using var f32 = new Mat();
        resized.ConvertTo(f32, MatType.CV_32FC3);
        var data = ToFloats(f32);

        var input = new DenseTensor<float>(new[] { 1, 3, RecH, imgW });   // zero padded on the right
        var span = input.Buffer.Span;
        for (int y = 0; y < RecH; y++)
            for (int x = 0; x < rw; x++)
                for (int c = 0; c < 3; c++)
                    span[c * RecH * imgW + y * imgW + x] = (data[(y * rw + x) * 3 + c] / 255f - 0.5f) / 0.5f;

        using var outputs = rec.Session.Run(new[] { NamedOnnxValue.CreateFromTensor(rec.Input, input) });
        var t = outputs.First().AsTensor<float>();
        int steps = t.Dimensions[1], classes = t.Dimensions[2];
        var p = t.ToArray();

        // models normally output probabilities; apply softmax if they output logits
        double firstSum = 0;
        for (int k = 0; k < classes; k++) firstSum += p[k];
        bool needSoftmax = Math.Abs(firstSum - 1.0) > 0.01;

        var sb = new StringBuilder();
        double scoreSum = 0; int kept = 0, prev = -1;
        for (int s = 0; s < steps; s++)
        {
            int off = s * classes, best = 0;
            float max = float.MinValue;
            for (int k = 0; k < classes; k++)
                if (p[off + k] > max) { max = p[off + k]; best = k; }

            double prob = max;
            if (needSoftmax)
            {
                double sum = 0;
                for (int k = 0; k < classes; k++) sum += Math.Exp(p[off + k] - max);
                prob = 1.0 / sum;
            }
            if (best != 0 && best != prev)
            {
                sb.Append(best < rec.Chars.Count ? rec.Chars[best] : " ");
                scoreSum += prob; kept++;
            }
            prev = best;
        }
        return kept == 0 ? ("", 0.0) : (sb.ToString(), scoreSum / kept);
    }

    public void Dispose()
    {
        _det.Dispose();
        foreach (var r in _rec.Values) r.Session.Dispose();
    }


    static readonly Regex VisualRun = new(
    @"\+?[a-zA-Z0-9\u0660-\u0669](?:(?:[a-zA-Z0-9\u0660-\u0669:*./,%+\-]|(?<=[a-zA-Z]) (?=[a-zA-Z]))*[a-zA-Z0-9\u0660-\u0669%])?|[\uD800-\uDBFF][\uDC00-\uDFFF]|.",
    RegexOptions.Singleline);

    static string VisualToLogical(string s){
        if (!Regex.IsMatch(s, @"[\u0600-\u06FF]")) return s;
        const string from = "()[]<>{}", to = ")(][><}{";
        return string.Concat(VisualRun.Matches(s).Reverse().Select(m =>
        {
            int i = m.Length == 1 ? from.IndexOf(m.Value[0]) : -1;
            return i >= 0 ? to[i].ToString() : m.Value;
    }));
}


}