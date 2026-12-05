#import <NaturalLanguage/NaturalLanguage.h>
#import <string.h>

// The model ships with macOS. A positive score requires the requested language to rank first.
double ds_language_score(const char *text, const char *language) {
    @autoreleasepool {
        NSString *s = [NSString stringWithUTF8String:text];
        NSString *wanted = [NSString stringWithUTF8String:language];
        if (!s || !wanted) return 0.0;
        NLLanguageRecognizer *recognizer = [[NLLanguageRecognizer alloc] init];
        [recognizer processString:s];
        if (![recognizer.dominantLanguage isEqualToString:wanted]) return 0.0;
        return [recognizer languageHypothesesWithMaximum:2][wanted].doubleValue;
    }
}
