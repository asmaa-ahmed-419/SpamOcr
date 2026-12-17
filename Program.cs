using PaddleOcrPort;
using System.Diagnostics;
using System.Text;

var process = Process.GetCurrentProcess();
var totalTimer = Stopwatch.StartNew();

// =====================================
// 1. Initialize OCR (CPU, local models)
// =====================================

using var cuda = new Microsoft.ML.OnnxRuntime.OrtCUDAProviderOptions();
var options = new Microsoft.ML.OnnxRuntime.SessionOptions();
// options.AppendExecutionProvider_CUDA(cuda);

var backend = new OnnxOcrBackend(
    "models/det/inference.onnx",
    new()
    {
        ["ar"] = new("models/ar_rec/inference.onnx", "models/ar_dict.txt"),
        ["fr"] = new("models/latin_rec/inference.onnx", "models/latin_dict.txt"),
    },
    options
);

backend.DetMaxSide = 1280;

PaddleOcr.Backend = backend;

// =====================================
// 2. Extract text from image
// =====================================

if (args.Length == 0)
{
    Console.WriteLine("Please provide an image path.");
    return;
}

string imagePath = args[0];

var sw = Stopwatch.StartNew();

string ocrText = PaddleOcr.PaddleExtractMerged(imagePath);

sw.Stop();

Console.WriteLine($"OCR Time: {sw.ElapsedMilliseconds} ms");

Console.WriteLine("\nOCR Text:");
Console.WriteLine(ocrText);

// =====================================
// 3. Preprocess extracted text
// =====================================

sw.Restart();

string message = TextPreprocessor.PreprocessText(
    ocrText,
    stripEmoji: true,
    maskNumbers: false,
    lowercase: true
);

sw.Stop();

Console.WriteLine($"Preprocessing Time: {sw.ElapsedMilliseconds} ms");

Console.WriteLine("\nCleaned Text:");
Console.WriteLine(message);

// =====================================
// 4. Save OCR and cleaned text to file
// =====================================

string outputPath = "ocr_result.txt";

var output = new StringBuilder();

output.AppendLine("========== OCR ORIGINAL TEXT ==========");
output.AppendLine(ocrText);

output.AppendLine();
output.AppendLine("========== CLEANED TEXT ==========");
output.AppendLine(message);

File.WriteAllText(outputPath, output.ToString(), Encoding.UTF8);

Console.WriteLine($"\nResults saved to: {Path.GetFullPath(outputPath)}");

// =====================================
// 5. Performance Monitoring
// =====================================

totalTimer.Stop();
process.Refresh();

Console.WriteLine("\n===== PERFORMANCE =====");
Console.WriteLine($"Total Time: {totalTimer.ElapsedMilliseconds} ms");
Console.WriteLine($"RAM: {process.WorkingSet64 / 1024 / 1024} MB");
Console.WriteLine($"Peak RAM: {process.PeakWorkingSet64 / 1024 / 1024} MB");
Console.WriteLine($"CPU Time: {process.TotalProcessorTime.TotalSeconds:F2} seconds");
