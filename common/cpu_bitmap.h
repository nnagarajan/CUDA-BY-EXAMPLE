#pragma once
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct CPUBitmap {
    unsigned char *pixels;
    int x, y;

    CPUBitmap(int w, int h) : x(w), y(h) {
        pixels = new unsigned char[x * y * 4];
        memset(pixels, 0, x * y * 4);
    }
    ~CPUBitmap() { delete[] pixels; }

    unsigned char *get_ptr() { return pixels; }
    long image_size() const { return x * y * 4; }

    void display_and_exit(const char *filename = "output.ppm") {
        FILE *fp = fopen(filename, "wb");
        if (!fp) { perror("fopen"); return; }
        fprintf(fp, "P6\n%d %d\n255\n", x, y);
        for (int i = 0; i < x * y; i++) {
            fputc(pixels[i*4 + 0], fp);
            fputc(pixels[i*4 + 1], fp);
            fputc(pixels[i*4 + 2], fp);
        }
        fclose(fp);
        printf("Saved %dx%d image to %s\n", x, y, filename);
    }
};
