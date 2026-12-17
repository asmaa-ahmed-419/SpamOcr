using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using PaddleOcrPort;
using Tokenizers.HuggingFace.Tokenizer;
using System.Text.Json;
using System.Diagnostics;


var process = Process.GetCurrentProcess();
var totalTimer = Stopwatch.StartNew();

Console.WriteLine("Available ONNX providers:");

foreach (var provider in OrtEnv.Instance().GetAvailableProviders()){
    Console.WriteLine(provider);
}


// =====================================
// 1. Initialize OCR
// =====================================

using var cuda = new OrtCUDAProviderOptions();
// cuda.UpdateOptions(new Dictionary<string, string>
// {
//     ["device_id"] = "0",
//     ["cudnn_conv_algo_search"] = "HEURISTIC",       // instead of EXHAUSTIVE
//     ["cudnn_conv_use_max_workspace"] = "0",         // don't reserve the biggest scratch buffer
//     ["arena_extend_strategy"] = "kSameAsRequested", // don't over-allocate in power-of-2 chunks
//     ["gpu_mem_limit"] = (3UL * 1024 * 1024 * 1024).ToString()  // per-session cap, adjust to your VRAM
// });

var options = new SessionOptions();
// options.AppendExecutionProvider_CUDA(cuda);


// var backend = new OnnxOcrBackend(
//     "models/det/inference.onnx",
//     new()
//     {
//         ["ar"] = new("models/ar_rec/inference.onnx", "models/ar_dict.txt"),
//         ["fr"] = new("models/latin_rec/inference.onnx", "models/latin_dict.txt"),
//     },
//     options
// );


var backend = new OnnxOcrBackend(
    "models/det/inference.onnx",
    new()
    {
        ["ar"] = new(
            "models/ar_rec/inference.onnx",
            "models/ar_dict.txt"
        ),
        ["fr"] = new(
            "models/latin_rec/inference.onnx",
            "models/latin_dict.txt"
        ),
    },
    options
);

backend.DetMaxSide = 1280;
PaddleOcr.Backend = backend;

// =====================================
// 2. Extract text from image
// =====================================

string imagePath = args[0];

var sw = Stopwatch.StartNew();
string ocrText = PaddleOcr.PaddleExtractMerged(imagePath);
sw.Stop();
Console.WriteLine($"OCR Time: {sw.ElapsedMilliseconds} ms");


Console.WriteLine("OCR Text:");
Console.WriteLine(ocrText);

sw.Restart();
string message = TextPreprocessor.PreprocessText(
    ocrText,stripEmoji: true,
    maskNumbers: false,lowercase: true
);
sw.Stop();
Console.WriteLine($"Preprocessing Time: {sw.ElapsedMilliseconds} ms");


Console.WriteLine("\nCleaned Text:");
Console.WriteLine(message);

if (string.IsNullOrWhiteSpace(message))
{
    Console.WriteLine("No text detected after preprocessing.");
    return;
}

Console.WriteLine("OCR Result:");
Console.WriteLine(message);

// =====================================
// 3. Initialize classification model
// =====================================

using var session = new InferenceSession(
    "models/onnx/model.onnx",
    options
);

var tokenizer = Tokenizer.FromFile("models/onnx/tokenizer.json");

using var config = JsonDocument.Parse(
    File.ReadAllText("models/onnx/config.json")
);

var labels = config.RootElement
    .GetProperty("id2label")
    .EnumerateObject()
    .Select(x => x.Value.GetString()!)
    .ToArray();

// =====================================
// 4. Tokenize OCR text
// =====================================

var encoding = tokenizer.Encode(
    message,
    true,
    includeTypeIds: false,
    includeAttentionMask: true
).First();

var ids = encoding.Ids;
var mask = encoding.AttentionMask;

// =====================================
// 5. Create input tensors
// =====================================

var inputIds = new DenseTensor<long>(
    ids.Select(x => (long)x).ToArray(),
    new[] { 1, ids.Count }
);

var attentionMask = new DenseTensor<long>(
    mask.Select(x => (long)x).ToArray(),
    new[] { 1, mask.Count }
);

// =====================================
// 6. Run classification
// =====================================

var inputs = new[]
{
    NamedOnnxValue.CreateFromTensor("input_ids", inputIds),
    NamedOnnxValue.CreateFromTensor("attention_mask", attentionMask)
};

sw.Restart();
using var results = session.Run(inputs);
sw.Stop();
Console.WriteLine($"Inference Time: {sw.ElapsedMilliseconds} ms");


// =====================================
// 7. Get prediction
// =====================================

var logits = results.First().AsEnumerable<float>().ToArray();

int predictedClass = Array.IndexOf(logits, logits.Max());

float[] probabilities = Softmax(logits);

Console.WriteLine("\nClassification Result:");
Console.WriteLine($"Prediction: {labels[predictedClass]}");
Console.WriteLine($"Confidence: {probabilities[predictedClass]:P2}");


// File.WriteAllText(
//     "ocr_output.txt",
//     ocrText,
//     new System.Text.UTF8Encoding(true)
// );

// File.WriteAllText(
//     "cleaned_output.txt",
//     message,
//     new System.Text.UTF8Encoding(true)
// );

// =====================================
// 8. Softmax
// =====================================

static float[] Softmax(float[] logits){
    float max = logits.Max();

    var exp = logits
        .Select(x => MathF.Exp(x - max))
        .ToArray();

    float sum = exp.Sum();

    return exp.Select(x => x / sum).ToArray();
}

// =============== Monitor ===============

totalTimer.Stop();

process.Refresh();

Console.WriteLine("\n===== PERFORMANCE =====");

Console.WriteLine(
    $"Total Time: {totalTimer.ElapsedMilliseconds} ms"
);

Console.WriteLine(
    $"RAM: {process.WorkingSet64 / 1024 / 1024} MB"
);

Console.WriteLine(
    $"Peak RAM: {process.PeakWorkingSet64 / 1024 / 1024} MB"
);

Console.WriteLine(
    $"CPU Time: {process.TotalProcessorTime.TotalSeconds:F2} seconds"
);

