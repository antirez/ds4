#import <Foundation/Foundation.h>
#include "ds4_glm54_vocab.h"

enum { max_piece = 512 };

static bool valid_split(NSDictionary *pre) {
    if (![pre isKindOfClass:NSDictionary.class] || ![pre[@"type"] isEqual:@"Sequence"]) return false;
    NSArray *parts = pre[@"pretokenizers"];
    if (![parts isKindOfClass:NSArray.class] || parts.count != 2) return false;
    NSDictionary *split = parts[0], *bytes = parts[1];
    NSString *regex = @"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}|"
                       " ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
    return [split isKindOfClass:NSDictionary.class] && [split[@"type"] isEqual:@"Split"] &&
           [split[@"pattern"] isEqual:@{@"Regex": regex}] && [split[@"behavior"] isEqual:@"Isolated"] &&
           [split[@"invert"] isEqual:@NO] && [bytes isKindOfClass:NSDictionary.class] &&
           [bytes[@"type"] isEqual:@"ByteLevel"] && [bytes[@"add_prefix_space"] isEqual:@NO] &&
           [bytes[@"use_regex"] isEqual:@NO];
}

/* GLM lists every valid split of a token together, in token ID order.
 * Check that order before using ds4's token-ID BPE ranks. */
static bool valid_merges(NSDictionary *base, NSArray *merges) {
    if (![merges isKindOfClass:NSArray.class] || merges.count != 321649) return false;
    int seen[max_piece] = {0};
    int last = 255;
    for (NSArray *pair in merges) {
        if (![pair isKindOfClass:NSArray.class] || pair.count != 2) return false;
        NSString *a = pair[0], *b = pair[1];
        if (![a isKindOfClass:NSString.class] || ![b isKindOfClass:NSString.class] ||
            a.length >= max_piece || !base[a] || !base[b]) return false;
        int token = [base[[a stringByAppendingString:b]] intValue];
        if (token < 256 || token < last || token > last + 1 || seen[a.length] == token) return false;
        seen[a.length] = token;
        last = token;
    }
    return last == GLM54_BASE_TOKENS - 1;
}

static bool add_piece(struct ds4_vocab *vocab, NSString *text, NSNumber *number,
                      int first, int end, char **cursor) {
    if (![number isKindOfClass:NSNumber.class] ||
        CFGetTypeID((__bridge CFTypeRef)number) != CFNumberGetTypeID() ||
        CFNumberIsFloatType((__bridge CFNumberRef)number) ||
        number.longLongValue < first || number.longLongValue >= end) return false;
    NSUInteger n = [text lengthOfBytesUsingEncoding:NSUTF8StringEncoding];
    if (!n || ![text getBytes:*cursor maxLength:n usedLength:NULL encoding:NSUTF8StringEncoding
                       options:0 range:NSMakeRange(0, text.length) remainingRange:NULL] ||
        memchr(*cursor, 0, n)) return false;
    if (!glm54_add_piece(vocab, number.intValue, *cursor, n)) return false;
    *cursor += n;
    return true;
}

static char *parse_vocab(NSDictionary *json, struct ds4_vocab *vocab) {
    if (![json isKindOfClass:NSDictionary.class]) return NULL;
    NSDictionary *model = json[@"model"], *decoder = json[@"decoder"];
    if (![model isKindOfClass:NSDictionary.class] || ![model[@"type"] isEqual:@"BPE"] ||
        ![model[@"ignore_merges"] isEqual:@YES] || ![model[@"byte_fallback"] isEqual:@NO] ||
        ![decoder isKindOfClass:NSDictionary.class] || ![decoder[@"type"] isEqual:@"ByteLevel"] ||
        json[@"normalizer"] != NSNull.null || !valid_split(json[@"pre_tokenizer"])) return NULL;
    NSDictionary *base = model[@"vocab"];
    NSArray *added = json[@"added_tokens"];
    if (![base isKindOfClass:NSDictionary.class] || base.count != GLM54_BASE_TOKENS ||
        ![added isKindOfClass:NSArray.class] || added.count != GLM54_TEXT_TOKENS - GLM54_BASE_TOKENS)
        return NULL;

    size_t size = 0;
    for (NSString *piece in base) {
        if (!piece.length || piece.length > max_piece) return NULL;
        size += [piece lengthOfBytesUsingEncoding:NSUTF8StringEncoding];
    }
    for (NSDictionary *entry in added) {
        if (![entry isKindOfClass:NSDictionary.class]) return NULL;
        NSString *piece = entry[@"content"];
        if (![piece isKindOfClass:NSString.class] || !piece.length || piece.length > max_piece ||
            ![piece canBeConvertedToEncoding:NSASCIIStringEncoding]) return NULL;
        size += [piece lengthOfBytesUsingEncoding:NSUTF8StringEncoding];
    }

    char *storage = malloc(size), *cursor = storage;
    if (!storage) return NULL;
    for (NSString *piece in base) {
        if (!add_piece(vocab, piece, base[piece], 0, GLM54_BASE_TOKENS, &cursor)) goto fail;
    }
    for (NSDictionary *entry in added) {
        if (!add_piece(vocab, entry[@"content"], entry[@"id"],
                       GLM54_BASE_TOKENS, GLM54_TEXT_TOKENS, &cursor)) goto fail;
    }
    if (valid_merges(base, model[@"merges"])) return storage;
fail:
    free(storage);
    return NULL;
}

char *glm54_read_vocab(const char *root, struct ds4_vocab *vocab) {
    @autoreleasepool {
        NSString *dir = [NSString stringWithUTF8String:root];
        NSString *path = [dir stringByAppendingPathComponent:@"tokenizer.json"];
        NSError *error = nil;
        NSData *data = path ? [NSData dataWithContentsOfFile:path options:NSDataReadingMappedIfSafe
                                                       error:&error] : nil;
        id json = data && data.length <= 64 * 1024 * 1024 ?
            [NSJSONSerialization JSONObjectWithData:data options:0 error:&error] : nil;
        char *storage = parse_vocab(json, vocab);
        if (!storage) fprintf(stderr, "ds4-glm54: %s/tokenizer.json: %s\n", root,
                              error ? error.localizedDescription.UTF8String : "invalid GLM-5.4 tokenizer");
        return storage;
    }
}
