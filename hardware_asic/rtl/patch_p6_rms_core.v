// SPDX-License-Identifier: Apache-2.0
// Module: patch_p6_rms_core.v
// Project: EPC-GF180-V1 (Edge Physics Coprocessor)
// Description:
//   Zero-weight streaming 5-channel exposure-invariant RMS & dimensionless
//   level-set exceedance core (Patch P6 hardware realization).
//   Eliminates fixed 10^(0.5k) threshold collapse under 0.2x-5.0x camera
//   gain shifts while preserving cross-channel fluorescence stoichiometry.

`default_nettype none

module patch_p6_rms_core (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        enable,
    input  wire        frame_start,

    // Streaming pixel input across 5 physical channels (ch = 0..4)
    input  wire        pix_valid,
    input  wire [2:0]  ch_idx,
    input  wire [15:0] pix_in,
    input  wire [15:0] rms_ref_in, // Active channel RMS threshold reference

    // Per-channel 48-bit sum-of-squares outputs (for RMS & cross-channel ratios)
    output reg  [47:0] sum_sq_ch0,
    output reg  [47:0] sum_sq_ch1,
    output reg  [47:0] sum_sq_ch2,
    output reg  [47:0] sum_sq_ch3,
    output reg  [47:0] sum_sq_ch4,

    // Packed 4-level dimensionless exceedance counters per channel:
    //   [7:0]   count(pix > 0.5 * RMS)
    //   [15:8]  count(pix > 1.0 * RMS)
    //   [23:16] count(pix > 2.0 * RMS)
    //   [31:24] count(pix > 4.0 * RMS)
    // (Saturating 8-bit counters scaled by stride or direct micro-tile counts)
    output reg  [31:0] exceed_ch0,
    output reg  [31:0] exceed_ch1,
    output reg  [31:0] exceed_ch2,
    output reg  [31:0] exceed_ch3,
    output reg  [31:0] exceed_ch4
);

    // Pure bit-shift dimensionless thresholds (zero dividers!)
    wire [17:0] pix_ext = {2'b00, pix_in};
    wire [17:0] th_0p5  = {3'b000, rms_ref_in[15:1]}; // 0.5 * RMS
    wire [17:0] th_1p0  = {2'b00,  rms_ref_in};       // 1.0 * RMS
    wire [17:0] th_2p0  = {1'b0,   rms_ref_in, 1'b0}; // 2.0 * RMS
    wire [17:0] th_4p0  = {rms_ref_in, 2'b00};        // 4.0 * RMS

    wire gt_0p5 = (pix_ext > th_0p5);
    wire gt_1p0 = (pix_ext > th_1p0);
    wire gt_2p0 = (pix_ext > th_2p0);
    wire gt_4p0 = (pix_ext > th_4p0);

    // Registered Stage-1 product for 25-50 MHz timing closure
    reg        s1_valid;
    reg [2:0]  s1_ch;
    reg [31:0] s1_sq;
    reg [3:0]  s1_gt;

    function [31:0] inc_packed4;
        input [31:0] cur;
        input [3:0]  flags;
        reg [7:0] c0, c1, c2, c3;
        begin
            c0 = (flags[0] && (cur[7:0]   != 8'hFF)) ? (cur[7:0]   + 8'd1) : cur[7:0];
            c1 = (flags[1] && (cur[15:8]  != 8'hFF)) ? (cur[15:8]  + 8'd1) : cur[15:8];
            c2 = (flags[2] && (cur[23:16] != 8'hFF)) ? (cur[23:16] + 8'd1) : cur[23:16];
            c3 = (flags[3] && (cur[31:24] != 8'hFF)) ? (cur[31:24] + 8'd1) : cur[31:24];
            inc_packed4 = {c3, c2, c1, c0};
        end
    endfunction

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s1_valid   <= 1'b0;
            s1_ch      <= 3'd0;
            s1_sq      <= 32'd0;
            s1_gt      <= 4'd0;
            sum_sq_ch0 <= 48'd0;
            sum_sq_ch1 <= 48'd0;
            sum_sq_ch2 <= 48'd0;
            sum_sq_ch3 <= 48'd0;
            sum_sq_ch4 <= 48'd0;
            exceed_ch0 <= 32'd0;
            exceed_ch1 <= 32'd0;
            exceed_ch2 <= 32'd0;
            exceed_ch3 <= 32'd0;
            exceed_ch4 <= 32'd0;
        end else if (frame_start) begin
            s1_valid   <= 1'b0;
            sum_sq_ch0 <= 48'd0;
            sum_sq_ch1 <= 48'd0;
            sum_sq_ch2 <= 48'd0;
            sum_sq_ch3 <= 48'd0;
            sum_sq_ch4 <= 48'd0;
            exceed_ch0 <= 32'd0;
            exceed_ch1 <= 32'd0;
            exceed_ch2 <= 32'd0;
            exceed_ch3 <= 32'd0;
            exceed_ch4 <= 32'd0;
        end else if (enable) begin
            // Stage 1: square + dimensionless threshold flags
            s1_valid <= pix_valid;
            if (pix_valid) begin
                s1_ch <= ch_idx;
                s1_sq <= pix_in * pix_in;
                s1_gt <= {gt_4p0, gt_2p0, gt_1p0, gt_0p5};
            end

            // Stage 2: channel-banked accumulation
            if (s1_valid) begin
                case (s1_ch)
                    3'd0: begin
                        sum_sq_ch0 <= sum_sq_ch0 + {16'd0, s1_sq};
                        exceed_ch0 <= inc_packed4(exceed_ch0, s1_gt);
                    end
                    3'd1: begin
                        sum_sq_ch1 <= sum_sq_ch1 + {16'd0, s1_sq};
                        exceed_ch1 <= inc_packed4(exceed_ch1, s1_gt);
                    end
                    3'd2: begin
                        sum_sq_ch2 <= sum_sq_ch2 + {16'd0, s1_sq};
                        exceed_ch2 <= inc_packed4(exceed_ch2, s1_gt);
                    end
                    3'd3: begin
                        sum_sq_ch3 <= sum_sq_ch3 + {16'd0, s1_sq};
                        exceed_ch3 <= inc_packed4(exceed_ch3, s1_gt);
                    end
                    3'd4: begin
                        sum_sq_ch4 <= sum_sq_ch4 + {16'd0, s1_sq};
                        exceed_ch4 <= inc_packed4(exceed_ch4, s1_gt);
                    end
                    default: begin end
                endcase
            end
        end
    end

endmodule

`default_nettype wire
