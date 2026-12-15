using System.Text;
using System.Text.RegularExpressions;

public static class TextPreprocessor{
    private static readonly Regex PhoneRegex =
        new(@"\+\d[\d\s().-]{7,}\d");

    private static readonly Regex NumberRegex =
        new(@"\d+(?:[.,\u202f]\d+)*");

    private static readonly Regex ArabicMarksRegex =
        new(@"[\u064B-\u065F\u0670\u0640]");

    private static readonly Regex RepeatedCharsRegex =
        new(@"(\w)\1{3,}", RegexOptions.IgnoreCase);

    private static readonly Regex WhitespaceRegex =
        new(@"\s+");

    private static readonly Regex ArabicRegex =
        new(@"[\u0600-\u06FF]");

    private static readonly Regex TurkishRegex =
        new(@"[ğşıİĞŞ]");

    // Remove emojis using Unicode code points.
    private static string RemoveEmojis(string text){
        var result = new StringBuilder();

        for (int i = 0; i < text.Length;){
            int codePoint = char.ConvertToUtf32(text, i);
            int charLength =
                char.IsSurrogatePair(text, i) ? 2 : 1;
            bool isEmoji =
                (codePoint >= 0x1F000 && codePoint <= 0x1FAFF) ||
                (codePoint >= 0x2300 && codePoint <= 0x23FF) ||
                (codePoint >= 0x2600 && codePoint <= 0x27BF) ||
                (codePoint >= 0x2B00 && codePoint <= 0x2BFF) ||
                codePoint == 0xFE0F ||
                codePoint == 0x200D ||
                codePoint == 0x2060;
            if (!isEmoji) result.Append(text, i, charLength);
                else result.Append(' ');
            i += charLength;
        }
        return result.ToString();
    }

    public static string GuessLang(string text){
        if (ArabicRegex.IsMatch(text))
            return "ar";
        if (TurkishRegex.IsMatch(text))
            return "tr";
        return null;
    }

    public static string PreprocessText(
        string text,
        bool stripEmoji = true,
        bool maskNumbers = false,
        bool lowercase = true)
    {
        text ??= "";
        string lang = GuessLang(text);
        return CleanText(
            text,
            lang,
            stripEmoji,
            maskNumbers,
            lowercase
        );
    }

    public static string CleanText(
        string text,
        string lang = null,
        bool stripEmoji = true,
        bool maskNumbers = false,
        bool lowercase = true)
    {
        text ??= "";
        // Reduce repeated characters
        text = RepeatedCharsRegex.Replace(text, "$1");
        // Unicode normalization
        text = text.Normalize(NormalizationForm.FormKC);

        // Convert Arabic digits to Western digits
        var arabicDigits = "٠١٢٣٤٥٦٧٨٩";
        var westernDigits = "0123456789";

        for (int i = 0; i < arabicDigits.Length; i++){
            text = text.Replace(arabicDigits[i], westernDigits[i]);
        }

        // Mask phone numbers
        text = PhoneRegex.Replace(text, " <PHONE> ");

        // Remove emojis
        if (stripEmoji)
            text = RemoveEmojis(text);

        // Mask numbers
        if (maskNumbers)
            text = NumberRegex.Replace(text, " <NUM> ");

        // Arabic normalization
        if (lang == "ar" || ArabicMarksRegex.IsMatch(text)){
            text = ArabicMarksRegex.Replace(text, "");
            text = Regex.Replace(text, "[إأآ]", "ا");
        }

        // Lowercase
        if (lowercase){
            if (lang == "tr"){
                text = text.Replace("I", "ı")
                           .Replace("İ", "i");
            }
            text = text.ToLowerInvariant();
        }

        // Normalize whitespace
        return WhitespaceRegex.Replace(text, " ").Trim();
    }
}
