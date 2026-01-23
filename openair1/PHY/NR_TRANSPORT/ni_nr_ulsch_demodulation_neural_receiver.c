#include "PHY/defs_gNB.h"
#include "PHY/phy_extern.h"
#include "nr_transport_proto.h"
#include "PHY/impl_defs_top.h"
#include "PHY/NR_TRANSPORT/nr_sch_dmrs.h"
#include "PHY/NR_REFSIG/dmrs_nr.h"
#include "PHY/NR_REFSIG/ptrs_nr.h"
#include "PHY/NR_ESTIMATION/nr_ul_estimation.h"
#include "PHY/defs_nr_common.h"
#include "common/utils/nr/nr_common.h"
#include <openair1/PHY/TOOLS/phy_scope_interface.h>
#include "PHY/sse_intrin.h"


//NI Modifications
#include "T.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <complex.h>
#include <string.h>
#include <sys/time.h>
#include <unistd.h>
#include <math.h>
#include "support_lti_6g_sw/tensorflow_c_api/neural_rx_lib/test_inference_dummy_c_api.h"
#include "PHY/log_tools.h"

//#define DEPUG_PUSCH_DMRS
//#define DEPUG_PUSCH_INNER_RX_CONFIG
// ----------- Write to files -----------
// DMRS
//#define DEPUG_PUSCH_DMRS_TO_FILE
// Channel Estimates
//#define DEPUG_PUSCH_CH_EST_SLOT_INT16_TO_FILE
//#define DEPUG_PUSCH_CH_EST_FP32_TO_FILE
//#define DEPUG_PUSCH_CH_EST_TRAD_TO_FILE
// Rx FD
//#define DEBUG_RX_FD_SLOT_INT16_TO_FILE
//#define DEBUG_RX_FD_SLOT_FP32_TO_FILE
//#define DEBUG_RX_FD_EXT_TRAD_SLOT_TO_FILE
// LLRs
//#define DEBUG_LLRs_SLOT_NEURAL_RX_TO_FILE
//#define DEBUG_LLRs_EXT_SLOT_NEURAL_RX_TO_FILE
//#define DEBUG_LLRs_SLOT_TRAD_RX_TO_FILE
// Unscrambled LLRs
//#define DEBUG_LLRs_UNSCRAMBLED_SLOT_TRAD_RX_TO_FILE
//#define DEBUG_LLRs_UNSCRAMBLED_SLOT_NEURAL_RX_TO_FILE

// To Select neural receiver - deep Rx and Traditional Rx
int enable_gnb_trad_receiver = false; 
int enable_gnb_neural_llrs = true; 
  // true (default): Use LLRs from neural Rx
  // false: Use LLRs from Traditional Rx 
  //      --> only used if traditional Rx is enabled
uint8_t numLLRs_nueral_rx = 6;
float llrs_scaling_factor = 1;

int enable_print_elapsed_time_per_operation = false; // 0:No, 1:Yes
char filename[200];
char prefix_filename[200];

long mem_init_start_time = 0; 
long mem_init_end_time = 0; 
bool captureData = true;

float chn_est_based_scale_factor = 1.0;
char trace_time_stamp_neural_str[30];

//NI Modifications
static void copy_c16_memory_to_c16_memory (c16_t *mem_sink, int offset_sink, c16_t *mem_source, int offset_source, int length){
  c16_t *mem_sink_ptr   = &mem_sink[offset_sink];  
  c16_t *mem_source_ptr = &mem_source[offset_source];         
  memcpy(mem_sink_ptr , &mem_source_ptr[0], length * sizeof(c16_t));
  }

static void copy_int16_symbol_memory_to_slot_memory (int16_t *data_source,
                                  int16_t *data_sink,int offset, int length){
  int16_t *data_source_ptr    = &data_source[0];           
  int16_t *data_sink_pt   = &data_sink[offset];
  memcpy(data_sink_pt, &data_source_ptr[0], length * sizeof(int16_t));
  }


#define INVALID_VALUE 255

static void copy_uncomp_rx_fd_to_pusch_rx_comp(NR_gNB_PUSCH *pusch_vars, c16_t *rxFext_slot_mem, int nrOfLayers, int nb_rx_ant,int startSymbol, int numSymbols, int buffer_length)
{ 
  for (int i = 0; i < nrOfLayers; i++)
      memset(&pusch_vars->rxdataF_comp[i*nb_rx_ant][numSymbols * buffer_length], 0, sizeof(int32_t) * buffer_length);


  for (int symbol = startSymbol; symbol < startSymbol + numSymbols; symbol++)
    for (int aatx = 0; aatx < nrOfLayers; aatx++) {
      simde__m256i *rxComp_256 =     (simde__m256i*) &pusch_vars->rxdataF_comp[aatx * nb_rx_ant][symbol * buffer_length];

      for (int aarx = 0; aarx < nb_rx_ant; aarx++) {
        simde__m256i *rxF_256 = (simde__m256i*) &rxFext_slot_mem[aarx * buffer_length * symbol];
        for (int i = 0; i < buffer_length; i++) 
        {
          rxComp_256[i] = rxF_256[i]; 
        }
    }
  }
}

void nr_idft_new(int32_t *z, uint32_t Msc_PUSCH)
{

  simde__m128i idft_in128[1][3240], idft_out128[1][3240];
  simde__m128i norm128;
  int16_t *idft_in0 = (int16_t*)idft_in128[0], *idft_out0 = (int16_t*)idft_out128[0];

  int i, ip;

  LOG_T(PHY,"Doing lte_idft for Msc_PUSCH %d\n",Msc_PUSCH);

  if ((Msc_PUSCH % 1536) > 0) {
    // conjugate input
    for (i = 0; i < (Msc_PUSCH>>2); i++) {
      *&(((simde__m128i*)z)[i]) = simde_mm_sign_epi16(*&(((simde__m128i*)z)[i]), *(simde__m128i*)&conjugate2[0]);
    }
    for (i = 0, ip = 0; i < Msc_PUSCH; i++, ip+=4)
      ((uint32_t*)idft_in0)[ip+0] = z[i];
  }

  switch (Msc_PUSCH) {
    case 12:
      dft(DFT_12,(int16_t *)idft_in0, (int16_t *)idft_out0,0);

      norm128 = simde_mm_set1_epi16(9459);

      for (i = 0; i < 12; i++) {
        ((simde__m128i*)idft_out0)[i] = simde_mm_slli_epi16(simde_mm_mulhi_epi16(((simde__m128i*)idft_out0)[i], norm128), 1);
      }

      break;

    case 24:
      dft(DFT_24,idft_in0, idft_out0, 1);
      break;

    case 36:
      dft(DFT_36,idft_in0, idft_out0, 1);
      break;

    case 48:
      dft(DFT_48,idft_in0, idft_out0, 1);
      break;

    case 60:
      dft(DFT_60,idft_in0, idft_out0, 1);
      break;

    case 72:
      dft(DFT_72,idft_in0, idft_out0, 1);
      break;

    case 96:
      dft(DFT_96,idft_in0, idft_out0, 1);
      break;

    case 108:
      dft(DFT_108,idft_in0, idft_out0, 1);
      break;

    case 120:
      dft(DFT_120,idft_in0, idft_out0, 1);
      break;

    case 144:
      dft(DFT_144,idft_in0, idft_out0, 1);
      break;

    case 180:
      dft(DFT_180,idft_in0, idft_out0, 1);
      break;

    case 192:
      dft(DFT_192,idft_in0, idft_out0, 1);
      break;

    case 216:
      dft(DFT_216,idft_in0, idft_out0, 1);
      break;

    case 240:
      dft(DFT_240,idft_in0, idft_out0, 1);
      break;

    case 288:
      dft(DFT_288,idft_in0, idft_out0, 1);
      break;

    case 300:
      dft(DFT_300,idft_in0, idft_out0, 1);
      break;

    case 324:
      dft(DFT_324,(int16_t*)idft_in0, (int16_t*)idft_out0, 1);
      break;

    case 360:
      dft(DFT_360,(int16_t*)idft_in0, (int16_t*)idft_out0, 1);
      break;

    case 384:
      dft(DFT_384,(int16_t*)idft_in0, (int16_t*)idft_out0, 1);
      break;

    case 432:
      dft(DFT_432,(int16_t*)idft_in0, (int16_t*)idft_out0, 1);
      break;

    case 480:
      dft(DFT_480,(int16_t*)idft_in0, (int16_t*)idft_out0, 1);
      break;

    case 540:
      dft(DFT_540,(int16_t*)idft_in0, (int16_t*)idft_out0, 1);
      break;

    case 576:
      dft(DFT_576,(int16_t*)idft_in0, (int16_t*)idft_out0, 1);
      break;

    case 600:
      dft(DFT_600,(int16_t*)idft_in0, (int16_t*)idft_out0, 1);
      break;

    case 648:
      dft(DFT_648,(int16_t*)idft_in0, (int16_t*)idft_out0, 1);
      break;

    case 720:
      dft(DFT_720,(int16_t*)idft_in0, (int16_t*)idft_out0, 1);
      break;

    case 768:
      dft(DFT_768,(int16_t*)idft_in0, (int16_t*)idft_out0, 1);
      break;

    case 864:
      dft(DFT_864,(int16_t*)idft_in0, (int16_t*)idft_out0, 1);
      break;

    case 900:
      dft(DFT_900,(int16_t*)idft_in0, (int16_t*)idft_out0, 1);
      break;

    case 960:
      dft(DFT_960,(int16_t*)idft_in0, (int16_t*)idft_out0, 1);
      break;

    case 972:
      dft(DFT_972,(int16_t*)idft_in0, (int16_t*)idft_out0, 1);
      break;

    case 1080:
      dft(DFT_1080,(int16_t*)idft_in0, (int16_t*)idft_out0, 1);
      break;

    case 1152:
      dft(DFT_1152,(int16_t*)idft_in0, (int16_t*)idft_out0, 1);
      break;

    case 1200:
      dft(DFT_1200,idft_in0, idft_out0, 1);
      break;

    case 1296:
      dft(DFT_1296,(int16_t*)idft_in0, (int16_t*)idft_out0, 1);
      break;

    case 1440:
      dft(DFT_1440,(int16_t*)idft_in0, (int16_t*)idft_out0, 1);
      break;

    case 1500:
      dft(DFT_1500,(int16_t*)idft_in0, (int16_t*)idft_out0, 1);
      break;

    case 1536:
      //dft(DFT_1536,(int16_t*)idft_in0, (int16_t*)idft_out0, 1);
      idft(IDFT_1536,(int16_t*)z, (int16_t*)z, 1);
      break;

    case 1620:
      dft(DFT_1620,(int16_t*)idft_in0, (int16_t*)idft_out0, 1);
      break;

    case 1728:
      dft(DFT_1728,(int16_t*)idft_in0, (int16_t*)idft_out0, 1);
      break;

    case 1800:
      dft(DFT_1800,(int16_t*)idft_in0, (int16_t*)idft_out0, 1);
      break;

    case 1920:
      dft(DFT_1920,(int16_t*)idft_in0, (int16_t*)idft_out0, 1);
      break;

    case 1944:
      dft(DFT_1944,(int16_t*)idft_in0, (int16_t*)idft_out0, 1);
      break;

    case 2160:
      dft(DFT_2160,(int16_t*)idft_in0, (int16_t*)idft_out0, 1);
      break;

    case 2304:
      dft(DFT_2304,(int16_t*)idft_in0, (int16_t*)idft_out0, 1);
      break;

    case 2400:
      dft(DFT_2400,(int16_t*)idft_in0, (int16_t*)idft_out0, 1);
      break;

    case 2592:
      dft(DFT_2592,(int16_t*)idft_in0, (int16_t*)idft_out0, 1);
      break;

    case 2700:
      dft(DFT_2700,(int16_t*)idft_in0, (int16_t*)idft_out0, 1);
      break;

    case 2880:
      dft(DFT_2880,(int16_t*)idft_in0, (int16_t*)idft_out0, 1);
      break;

    case 2916:
      dft(DFT_2916,(int16_t*)idft_in0, (int16_t*)idft_out0, 1);
      break;

    case 3000:
      dft(DFT_3000,(int16_t*)idft_in0, (int16_t*)idft_out0, 1);
      break;

    case 3072:
      //dft(DFT_3072,(int16_t*)idft_in0, (int16_t*)idft_out0, 1);
      idft(IDFT_3072,(int16_t*)z, (int16_t*)z, 1);
      break;

    case 3240:
      dft(DFT_3240,(int16_t*)idft_in0, (int16_t*)idft_out0, 1);
      break;

    default:
      // should not be reached
      LOG_E( PHY, "Unsupported Msc_PUSCH value of %"PRIu16"\n", Msc_PUSCH );
      return;
  }

  if ((Msc_PUSCH % 1536) > 0) {
    for (i = 0, ip = 0; i < Msc_PUSCH; i++, ip+=4)
      z[i] = ((uint32_t*)idft_out0)[ip];

    // conjugate output
    for (i = 0; i < (Msc_PUSCH>>2); i++) {
      ((simde__m128i*)z)[i] = simde_mm_sign_epi16(((simde__m128i*)z)[i], *(simde__m128i*)&conjugate2[0]);
    }
  }

  simde_mm_empty();
  simde_m_empty();

}

static void nr_ulsch_extract_rbs_per_symbol (c16_t* const rxdataF,
                                   c16_t* const chF,
                                   c16_t *rxFext,
                                   int rxoffset,
                                   int choffset,
                                   int aarx,
                                   int is_dmrs_symbol,
                                   nfapi_nr_pusch_pdu_t *pusch_pdu,
                                   NR_DL_FRAME_PARMS *frame_parms)
{
  int start_re = (frame_parms->first_carrier_offset + (pusch_pdu->rb_start + pusch_pdu->bwp_start) * NR_NB_SC_PER_RB)%frame_parms->ofdm_symbol_size;
  int nb_re_pusch = NR_NB_SC_PER_RB * pusch_pdu->rb_size;


  c16_t *rxF        = &rxdataF[rxoffset];
  c16_t *rxF_ext    = &rxFext[0];

  if (start_re + nb_re_pusch <= frame_parms->ofdm_symbol_size)
    memcpy(rxF_ext, &rxF[start_re], nb_re_pusch * sizeof(c16_t));
  else 
  {
    int neg_length = frame_parms->ofdm_symbol_size - start_re;
    int pos_length = nb_re_pusch - neg_length;
    memcpy(rxF_ext, &rxF[start_re], neg_length * sizeof(c16_t));
    memcpy(&rxF_ext[neg_length], rxF, pos_length * sizeof(c16_t));
  }
}

//NI Modifications
static void nr_ulsch_extract_rbs_per_slot (PHY_VARS_gNB *gNB,
                      NR_DL_FRAME_PARMS *frame_parms,
                      NR_gNB_PUSCH *pusch_vars, 
                      nfapi_nr_pusch_pdu_t *rel15_ul,
                      c16_t **rxF, 
                      c16_t **ul_ch, 
                      int soffset,
                      int symbol,
                      c16_t *rxFext_slot_mem)
{
  int nb_layer = rel15_ul->nrOfLayers;
  int nb_rx_ant = frame_parms->nb_antennas_rx;
  int dmrs_symbol_flag = (rel15_ul->ul_dmrs_symb_pos >> symbol) & 0x01;
  int buffer_length = (rel15_ul->rb_size * NR_NB_SC_PER_RB + 15) & ~15;

  c16_t rxFext[nb_rx_ant][buffer_length] __attribute__((aligned(32)));

  memset(rxFext, 0, sizeof(c16_t) * nb_rx_ant * buffer_length);

  int nb_re_pusch = NR_NB_SC_PER_RB * rel15_ul->rb_size;
  
  for (int aarx = 0; aarx < nb_rx_ant; aarx++) {
    for (int aatx = 0; aatx < nb_layer; aatx++) {
      nr_ulsch_extract_rbs_per_symbol(rxF[aarx],
                            (c16_t *)pusch_vars->ul_ch_estimates[aatx * nb_rx_ant + aarx],
                            rxFext[aarx],
                            soffset+(symbol * frame_parms->ofdm_symbol_size),
                            pusch_vars->dmrs_symbol * frame_parms->ofdm_symbol_size,
                            aarx,
                            dmrs_symbol_flag, 
                            rel15_ul,
                            frame_parms);
      // assume TX and Rx antennas are equal to one
      copy_c16_memory_to_c16_memory (rxFext_slot_mem, nb_re_pusch * symbol, rxFext[aarx], 0, nb_re_pusch);
    }
  }
}

static void nr_ulsch_extract_rbs (c16_t* const rxdataF,
                                   c16_t* const chF,
                                   c16_t *rxFext,
                                   c16_t *chFext,
                                   int rxoffset,
                                   int choffset,
                                   int aarx,
                                   int is_dmrs_symbol,
                                   nfapi_nr_pusch_pdu_t *pusch_pdu,
                                   NR_DL_FRAME_PARMS *frame_parms)
{
  uint8_t delta = 0;

  int start_re = (frame_parms->first_carrier_offset + (pusch_pdu->rb_start + pusch_pdu->bwp_start) * NR_NB_SC_PER_RB)%frame_parms->ofdm_symbol_size;
  int nb_re_pusch = NR_NB_SC_PER_RB * pusch_pdu->rb_size;


  c16_t *rxF        = &rxdataF[rxoffset];
  c16_t *rxF_ext    = &rxFext[0];
  c16_t *ul_ch0     = &chF[choffset]; 
  c16_t *ul_ch0_ext = &chFext[0];

  if (is_dmrs_symbol == 0) {
    if (start_re + nb_re_pusch <= frame_parms->ofdm_symbol_size)
      memcpy(rxF_ext, &rxF[start_re], nb_re_pusch * sizeof(c16_t));
    else 
    {
      int neg_length = frame_parms->ofdm_symbol_size - start_re;
      int pos_length = nb_re_pusch - neg_length;
      memcpy(rxF_ext, &rxF[start_re], neg_length * sizeof(c16_t));
      memcpy(&rxF_ext[neg_length], rxF, pos_length * sizeof(c16_t));
    }
   memcpy(ul_ch0_ext, ul_ch0, nb_re_pusch * sizeof(c16_t));
  }
  else if (pusch_pdu->dmrs_config_type == pusch_dmrs_type1) // 6 REs / PRB
  {
    AssertFatal(delta == 0 || delta == 1, "Illegal delta %d\n",delta);
    c16_t *rxF32        = &rxF[start_re];
    if (start_re + nb_re_pusch < frame_parms->ofdm_symbol_size) {
      for (int idx = 1 - delta; idx < nb_re_pusch; idx += 2) 
      {
        *rxF_ext++ = rxF32[idx];
        *ul_ch0_ext++ = ul_ch0[idx];
      }
    }
    else // handle the two pieces around DC
    {
      int neg_length = frame_parms->ofdm_symbol_size - start_re;
      int pos_length = nb_re_pusch - neg_length;
      int idx, idx2;
      for (idx = 1 - delta; idx < neg_length; idx += 2) 
      {
        *rxF_ext++ = rxF32[idx];
        *ul_ch0_ext++= ul_ch0[idx];
      }
      rxF32 = rxF;
      idx2 = idx;
      for (idx = 1 - delta; idx < pos_length; idx += 2, idx2 += 2) 
      {
        *rxF_ext++ = rxF32[idx];
        *ul_ch0_ext++ = ul_ch0[idx2];
      }
    }
  }
  else if (pusch_pdu->dmrs_config_type == pusch_dmrs_type2)  // 8 REs / PRB
  {
    AssertFatal(delta==0||delta==2||delta==4,"Illegal delta %d\n",delta);
    if (start_re + nb_re_pusch < frame_parms->ofdm_symbol_size) 
    {
      for (int idx = 0; idx < nb_re_pusch; idx ++) 
      {
        if (idx % 6 == 2 * delta || idx % 6 == 2 * delta + 1)
          continue;
        *rxF_ext++ = rxF[idx];
        *ul_ch0_ext++ = ul_ch0[idx];
      }
    }
    else 
    {
      int neg_length = frame_parms->ofdm_symbol_size - start_re;
      int pos_length = nb_re_pusch - neg_length;
      c16_t *rxF64 = &rxF[start_re];
      int idx, idx2;
      for (idx = 0; idx < neg_length; idx ++) 
      {
        if (idx % 6 == 2 * delta || idx % 6 == 2 * delta + 1)
          continue;
        *rxF_ext++ = rxF64[idx];
        *ul_ch0_ext++ = ul_ch0[idx];
      }
      rxF64 = rxF;
      idx2 = idx;
      for (idx = 0; idx < pos_length; idx++, idx2++) 
      {
        if (idx % 6 == 2 * delta || idx % 6 == 2 * delta + 1)
          continue;
        *rxF_ext++ = rxF64[idx];
        *ul_ch0_ext++ = ul_ch0[idx2];
      }
    }
  }
}

static void nr_ulsch_scale_channel(int **ul_ch_estimates_ext,
                                   NR_DL_FRAME_PARMS *frame_parms,
                                   uint8_t symbol,
                                   uint8_t is_dmrs_symbol,
                                   uint32_t len,
                                   uint8_t nrOfLayers,
                                   unsigned short nb_rb,
                                   int shift_ch_ext)
{
  // Determine scaling amplitude based the symbol
  int b = 3;
  short ch_amp = 1024 * 8;
  if (shift_ch_ext > 3) {
    b = 0;
    ch_amp >>= (shift_ch_ext - 3);
    if (ch_amp == 0) {
      ch_amp = 1;
    }
  } else {
    b -= shift_ch_ext;
  }
  simde__m128i ch_amp128 = simde_mm_set1_epi16(ch_amp); // Q3.13
  LOG_D(PHY, "Scaling PUSCH Chest in OFDM symbol %d by %d, pilots %d nb_rb %d NCP %d symbol %d\n", symbol, ch_amp, is_dmrs_symbol, nb_rb, frame_parms->Ncp, symbol);

  for (int aatx = 0; aatx < nrOfLayers; aatx++) {
    for (int aarx = 0; aarx < frame_parms->nb_antennas_rx; aarx++) {
      simde__m128i *ul_ch128 = (simde__m128i *)&ul_ch_estimates_ext[aatx * frame_parms->nb_antennas_rx + aarx][symbol * len];
      for (int i = 0; i < len >> 2; i++) {
        ul_ch128[i] = simde_mm_mulhi_epi16(ul_ch128[i], ch_amp128);
        ul_ch128[i] = simde_mm_slli_epi16(ul_ch128[i], b);
      }
    }
  }
}

static int get_nb_re_pusch (NR_DL_FRAME_PARMS *frame_parms, nfapi_nr_pusch_pdu_t *rel15_ul,int symbol) 
{
  uint8_t dmrs_symbol_flag = (rel15_ul->ul_dmrs_symb_pos >> symbol) & 0x01;
  if (dmrs_symbol_flag == 1) {
    if ((rel15_ul->ul_dmrs_symb_pos >> ((symbol + 1) % frame_parms->symbols_per_slot)) & 0x01)
      AssertFatal(1==0,"Double DMRS configuration is not yet supported\n");

    if (rel15_ul->dmrs_config_type == 0) {
      // if no data in dmrs cdm group is 1 only even REs have no data
      // if no data in dmrs cdm group is 2 both odd and even REs have no data
      return(rel15_ul->rb_size *(12 - (rel15_ul->num_dmrs_cdm_grps_no_data*6)));
    }
    else return(rel15_ul->rb_size *(12 - (rel15_ul->num_dmrs_cdm_grps_no_data*4)));
  } else return(rel15_ul->rb_size * NR_NB_SC_PER_RB);
}

// compute average channel_level on each (TX,RX) antenna pair
static void nr_ulsch_channel_level(int **ul_ch_estimates_ext,
                                   NR_DL_FRAME_PARMS *frame_parms,
                                   int32_t *avg,
                                   uint8_t symbol,
                                   uint32_t len,
                                   uint8_t nrOfLayers)
{
  simde__m128i *ul_ch128, avg128U;

  int16_t x = factor2(len);
  int16_t y = (len)>>x;

  for (int aatx = 0; aatx < nrOfLayers; aatx++) {
    for (int aarx = 0; aarx < frame_parms->nb_antennas_rx; aarx++) {
      //clear average level
      avg128U = simde_mm_setzero_si128();

      ul_ch128 = (simde__m128i *)&ul_ch_estimates_ext[aatx*frame_parms->nb_antennas_rx+aarx][symbol * len];

      for (int i = 0; i < len >> 2; i++) {
        avg128U = simde_mm_add_epi32(avg128U, simde_mm_srai_epi32(simde_mm_madd_epi16(ul_ch128[i], ul_ch128[i]), x));
      }

      avg[aatx*frame_parms->nb_antennas_rx+aarx] = (((int32_t*)&avg128U)[0] +
                                                    ((int32_t*)&avg128U)[1] +
                                                    ((int32_t*)&avg128U)[2] +
                                                    ((int32_t*)&avg128U)[3]) / y;
    }
  }

  simde_mm_empty();
  simde_m_empty();
}

static void nr_ulsch_channel_compensation(c16_t *rxFext,
                                          c16_t *chFext,
                                          c16_t *ul_ch_maga,
                                          c16_t *ul_ch_magb,
                                          c16_t *ul_ch_magc,
                                          int32_t **rxComp,
                                          c16_t *rho,
                                          NR_DL_FRAME_PARMS *frame_parms,
                                          nfapi_nr_pusch_pdu_t* rel15_ul,
                                          uint32_t symbol,
                                          uint32_t buffer_length,
                                          uint32_t output_shift)
{
  int mod_order = rel15_ul->qam_mod_order;
  int nrOfLayers = rel15_ul->nrOfLayers;
  int nb_rx_ant = frame_parms->nb_antennas_rx;

  simde__m256i QAM_ampa_256 = simde_mm256_setzero_si256();
  simde__m256i QAM_ampb_256 = simde_mm256_setzero_si256();
  simde__m256i QAM_ampc_256 = simde_mm256_setzero_si256();

  if (mod_order == 4) {
    QAM_ampa_256 = simde_mm256_set1_epi16(QAM16_n1);
    QAM_ampb_256 = simde_mm256_setzero_si256();
    QAM_ampc_256 = simde_mm256_setzero_si256();
  }
  else if (mod_order == 6) {
    QAM_ampa_256 = simde_mm256_set1_epi16(QAM64_n1);
    QAM_ampb_256 = simde_mm256_set1_epi16(QAM64_n2);
    QAM_ampc_256 = simde_mm256_setzero_si256();
  }
  else if (mod_order == 8) {
    QAM_ampa_256 = simde_mm256_set1_epi16(QAM256_n1);
    QAM_ampb_256 = simde_mm256_set1_epi16(QAM256_n2);
    QAM_ampc_256 = simde_mm256_set1_epi16(QAM256_n3);
  }

  simde__m256i xmmp0, xmmp1, xmmp2, xmmp3, xmmp4;
  simde__m256i complex_shuffle256 = simde_mm256_set_epi8(29,28,31,30,25,24,27,26,21,20,23,22,17,16,19,18,13,12,15,14,9,8,11,10,5,4,7,6,1,0,3,2);
  simde__m256i conj256 = simde_mm256_set_epi16(1,-1,1,-1,1,-1,1,-1,1,-1,1,-1,1,-1,1,-1);

  for (int aatx = 0; aatx < nrOfLayers; aatx++) {
    simde__m256i *rxComp_256 =     (simde__m256i*)     &rxComp[aatx * nb_rx_ant][symbol * buffer_length];
    simde__m256i *rxF_ch_maga_256 = (simde__m256i*)&ul_ch_maga[aatx * buffer_length];
    simde__m256i *rxF_ch_magb_256 = (simde__m256i*)&ul_ch_magb[aatx * buffer_length];
    simde__m256i *rxF_ch_magc_256 = (simde__m256i*)&ul_ch_magc[aatx * buffer_length];
    for (int aarx = 0; aarx < nb_rx_ant; aarx++) {
      simde__m256i *rxF_256 = (simde__m256i*) &rxFext[aarx * buffer_length];
      simde__m256i *chF_256 = (simde__m256i*) &chFext[(aatx * nb_rx_ant + aarx) * buffer_length];

      for (int i = 0; i < buffer_length >> 3; i++) 
      {
        xmmp0  = simde_mm256_madd_epi16(chF_256[i], rxF_256[i]);
        // xmmp0 contains real part of 4 consecutive outputs (32-bit) of conj(H_m[i])*R_m[i]
        xmmp1  = simde_mm256_shuffle_epi8(chF_256[i], complex_shuffle256);
        xmmp1  = simde_mm256_sign_epi16(xmmp1, conj256);
        xmmp1  = simde_mm256_madd_epi16(xmmp1, rxF_256[i]);
        // xmmp1 contains imag part of 4 consecutive outputs (32-bit) of conj(H_m[i])*R_m[i]
        xmmp0  = simde_mm256_srai_epi32(xmmp0, output_shift);
        xmmp1  = simde_mm256_srai_epi32(xmmp1, output_shift);
        xmmp2  = simde_mm256_unpacklo_epi32(xmmp0, xmmp1);
        xmmp3  = simde_mm256_unpackhi_epi32(xmmp0, xmmp1);
        xmmp4  = simde_mm256_packs_epi32(xmmp2, xmmp3);

        xmmp0 = simde_mm256_madd_epi16(chF_256[i], chF_256[i]); // |h|^2
        xmmp0 = simde_mm256_srai_epi32(xmmp0, output_shift); 
        xmmp0 = simde_mm256_packs_epi32(xmmp0, xmmp0);
        xmmp1 = simde_mm256_unpacklo_epi16(xmmp0, xmmp0);

        xmmp2 = simde_mm256_mulhrs_epi16(xmmp1, QAM_ampa_256);
        xmmp3 = simde_mm256_mulhrs_epi16(xmmp1, QAM_ampb_256);
        xmmp1 = simde_mm256_mulhrs_epi16(xmmp1, QAM_ampc_256);

        // MRC
        rxComp_256[i] = simde_mm256_add_epi16(rxComp_256[i], xmmp4); 
        if (mod_order > 2)
          rxF_ch_maga_256[i] = simde_mm256_add_epi16(rxF_ch_maga_256[i], xmmp2); 
        if (mod_order > 4)
          rxF_ch_magb_256[i] = simde_mm256_add_epi16(rxF_ch_magb_256[i], xmmp3); 
        if (mod_order > 6)
          rxF_ch_magc_256[i] = simde_mm256_add_epi16(rxF_ch_magc_256[i], xmmp1); 
      }
      if (rho != NULL) {
        for (int atx = 0; atx < nrOfLayers; atx++) {
          simde__m256i *rho_256  = (simde__m256i *   )&rho[(aatx * nrOfLayers + atx) * buffer_length];
          simde__m256i *chF_256  = (simde__m256i *)&chFext[(aatx * nb_rx_ant + aarx) * buffer_length];
          simde__m256i *chF2_256 = (simde__m256i *)&chFext[ (atx * nb_rx_ant + aarx) * buffer_length];
          for (int i = 0; i < buffer_length >> 3; i++) {
            // multiply by conjugated channel
            xmmp0 = simde_mm256_madd_epi16(chF_256[i], chF2_256[i]);
            // xmmp0 contains real part of 4 consecutive outputs (32-bit)
            xmmp1 = simde_mm256_shuffle_epi8(chF_256[i], complex_shuffle256);
            xmmp1 = simde_mm256_sign_epi16(xmmp1, conj256);
            xmmp1 = simde_mm256_madd_epi16(xmmp1, chF2_256[i]);
            // xmmp0 contains imag part of 4 consecutive outputs (32-bit)
            xmmp0 = simde_mm256_srai_epi32(xmmp0, output_shift);
            xmmp1 = simde_mm256_srai_epi32(xmmp1, output_shift);
            xmmp2 = simde_mm256_unpacklo_epi32(xmmp0, xmmp1);
            xmmp3 = simde_mm256_unpackhi_epi32(xmmp0, xmmp1);

            rho_256[i] = simde_mm256_adds_epi16(rho_256[i], simde_mm256_packs_epi32(xmmp2, xmmp3));
          }
        }
      }
    }
  }

  simde_mm_empty();
  simde_m_empty();
}

// Zero Forcing Rx function: nr_det_HhH()
static void nr_ulsch_det_HhH (int32_t *after_mf_00,//a
                              int32_t *after_mf_01,//b
                              int32_t *after_mf_10,//c
                              int32_t *after_mf_11,//d
                              int32_t *det_fin,//1/ad-bc
                              unsigned short nb_rb,
                              unsigned char symbol,
                              int32_t shift)
{
  int16_t nr_conjug2[8]__attribute__((aligned(16))) = {1,-1,1,-1,1,-1,1,-1} ;
  unsigned short rb;
  simde__m128i *after_mf_00_128,*after_mf_01_128, *after_mf_10_128, *after_mf_11_128, ad_re_128, bc_re_128; //ad_im_128, bc_im_128;
  simde__m128i *det_fin_128, det_re_128; //det_im_128, tmp_det0, tmp_det1;

  after_mf_00_128 = (simde__m128i *)after_mf_00;
  after_mf_01_128 = (simde__m128i *)after_mf_01;
  after_mf_10_128 = (simde__m128i *)after_mf_10;
  after_mf_11_128 = (simde__m128i *)after_mf_11;

  det_fin_128 = (simde__m128i *)det_fin;

  for (rb=0; rb<3*nb_rb; rb++) {

    //complex multiplication (I_a+jQ_a)(I_d+jQ_d) = (I_aI_d - Q_aQ_d) + j(Q_aI_d + I_aQ_d)
    //The imag part is often zero, we compute only the real part
    ad_re_128 = simde_mm_sign_epi16(after_mf_00_128[0],*(simde__m128i*)&nr_conjug2[0]);
    ad_re_128 = simde_mm_madd_epi16(ad_re_128,after_mf_11_128[0]); //Re: I_a0*I_d0 - Q_a1*Q_d1
    //ad_im_128 = simde_mm_shufflelo_epi16(after_mf_00_128[0], SIMDE_MM_SHUFFLE(2,3,0,1));//permutes IQs for the low 64 bits as [I_a0 Q_a1 I_a2 Q_a3]_64bits to [Q_a1 I_a0 Q_a3 I_a2]_64bits
    //ad_im_128 = simde_mm_shufflehi_epi16(ad_im_128, SIMDE_MM_SHUFFLE(2,3,0,1));//permutes IQs for the high 64 bits as [I_a0 Q_a1 I_a2 Q_a3]_64bits to [Q_a1 I_a0 Q_a3 I_a2]_64bits
    //ad_im_128 = simde_mm_madd_epi16(ad_im_128,after_mf_11_128[0]);//Im: (Q_aI_d + I_aQ_d)

    //complex multiplication (I_b+jQ_b)(I_c+jQ_c) = (I_bI_c - Q_bQ_c) + j(Q_bI_c + I_bQ_c)
    //The imag part is often zero, we compute only the real part
    bc_re_128 = simde_mm_sign_epi16(after_mf_01_128[0],*(simde__m128i*)&nr_conjug2[0]);
    bc_re_128 = simde_mm_madd_epi16(bc_re_128,after_mf_10_128[0]); //Re: I_b0*I_c0 - Q_b1*Q_c1
    //bc_im_128 = simde_mm_shufflelo_epi16(after_mf_01_128[0], SIMDE_MM_SHUFFLE(2,3,0,1));//permutes IQs for the low 64 bits as [I_b0 Q_b1 I_b2 Q_b3]_64bits to [Q_b1 I_b0 Q_b3 I_b2]_64bits
    //bc_im_128 = simde_mm_shufflehi_epi16(bc_im_128, SIMDE_MM_SHUFFLE(2,3,0,1));//permutes IQs for the high 64 bits as [I_b0 Q_b1 I_b2 Q_b3]_64bits to [Q_b1 I_b0 Q_b3 I_b2]_64bits
    //bc_im_128 = simde_mm_madd_epi16(bc_im_128,after_mf_10_128[0]);//Im: (Q_bI_c + I_bQ_c)

    det_re_128 = simde_mm_sub_epi32(ad_re_128, bc_re_128);
    //det_im_128 = simde_mm_sub_epi32(ad_im_128, bc_im_128);

    //det in Q30 format
    det_fin_128[0] = simde_mm_abs_epi32(det_re_128);


#ifdef DEBUG_DLSCH_DEMOD
     printf("\n Computing det_HhH_inv \n");
     //print_ints("det_re_128:",(int32_t*)&det_re_128);
     //print_ints("det_im_128:",(int32_t*)&det_im_128);
     print_ints("det_fin_128:",(int32_t*)&det_fin_128[0]);
#endif
    det_fin_128+=1;
    after_mf_00_128+=1;
    after_mf_01_128+=1;
    after_mf_10_128+=1;
    after_mf_11_128+=1;
  }
  simde_mm_empty();
  simde_m_empty();
}

/* Zero Forcing Rx function: nr_conjch0_mult_ch1()
 *
 *
 * */
static void nr_ulsch_conjch0_mult_ch1(int *ch0,
                                      int *ch1,
                                      int32_t *ch0conj_ch1,
                                      unsigned short nb_rb,
                                      unsigned char output_shift0)
{
  //This function is used to compute multiplications in H_hermitian * H matrix
  short nr_conjugate[8]__attribute__((aligned(16))) = {-1,1,-1,1,-1,1,-1,1};
  unsigned short rb;
  simde__m128i *dl_ch0_128,*dl_ch1_128, *ch0conj_ch1_128, mmtmpD0,mmtmpD1,mmtmpD2,mmtmpD3;

  dl_ch0_128 = (simde__m128i *)ch0;
  dl_ch1_128 = (simde__m128i *)ch1;

  ch0conj_ch1_128 = (simde__m128i *)ch0conj_ch1;

  for (rb=0; rb<3*nb_rb; rb++) {

    mmtmpD0 = simde_mm_madd_epi16(dl_ch0_128[0],dl_ch1_128[0]);
    mmtmpD1 = simde_mm_shufflelo_epi16(dl_ch0_128[0], SIMDE_MM_SHUFFLE(2,3,0,1));
    mmtmpD1 = simde_mm_shufflehi_epi16(mmtmpD1, SIMDE_MM_SHUFFLE(2,3,0,1));
    mmtmpD1 = simde_mm_sign_epi16(mmtmpD1,*(simde__m128i*)&nr_conjugate[0]);
    mmtmpD1 = simde_mm_madd_epi16(mmtmpD1,dl_ch1_128[0]);
    mmtmpD0 = simde_mm_srai_epi32(mmtmpD0,output_shift0);
    mmtmpD1 = simde_mm_srai_epi32(mmtmpD1,output_shift0);
    mmtmpD2 = simde_mm_unpacklo_epi32(mmtmpD0,mmtmpD1);
    mmtmpD3 = simde_mm_unpackhi_epi32(mmtmpD0,mmtmpD1);

    ch0conj_ch1_128[0] = simde_mm_packs_epi32(mmtmpD2,mmtmpD3);

    /*printf("\n Computing conjugates \n");
    print_shorts("ch0:",(int16_t*)&dl_ch0_128[0]);
    print_shorts("ch1:",(int16_t*)&dl_ch1_128[0]);
    print_shorts("pack:",(int16_t*)&ch0conj_ch1_128[0]);*/

    dl_ch0_128+=1;
    dl_ch1_128+=1;
    ch0conj_ch1_128+=1;
  }
  simde_mm_empty();
  simde_m_empty();
}

static simde__m128i nr_ulsch_comp_muli_sum(simde__m128i input_x,
                                           simde__m128i input_y,
                                           simde__m128i input_w,
                                           simde__m128i input_z,
                                           simde__m128i det)
{
  int16_t nr_conjug2[8]__attribute__((aligned(16))) = {1,-1,1,-1,1,-1,1,-1} ;

  simde__m128i xy_re_128, xy_im_128, wz_re_128, wz_im_128;
  simde__m128i output, tmp_z0, tmp_z1;

  // complex multiplication (x_re + jx_im)*(y_re + jy_im) = (x_re*y_re - x_im*y_im) + j(x_im*y_re + x_re*y_im)
  // the real part
  xy_re_128 = simde_mm_sign_epi16(input_x,*(simde__m128i*)&nr_conjug2[0]);
  xy_re_128 = simde_mm_madd_epi16(xy_re_128,input_y); //Re: (x_re*y_re - x_im*y_im)

  // the imag part
  xy_im_128 = simde_mm_shufflelo_epi16(input_x, SIMDE_MM_SHUFFLE(2,3,0,1));//permutes IQs for the low 64 bits as [I_a0 Q_a1 I_a2 Q_a3]_64bits to [Q_a1 I_a0 Q_a3 I_a2]_64bits
  xy_im_128 = simde_mm_shufflehi_epi16(xy_im_128, SIMDE_MM_SHUFFLE(2,3,0,1));//permutes IQs for the high 64 bits as [I_a0 Q_a1 I_a2 Q_a3]_64bits to [Q_a1 I_a0 Q_a3 I_a2]_64bits
  xy_im_128 = simde_mm_madd_epi16(xy_im_128,input_y);//Im: (x_im*y_re + x_re*y_im)

  // complex multiplication (w_re + jw_im)*(z_re + jz_im) = (w_re*z_re - w_im*z_im) + j(w_im*z_re + w_re*z_im)
  // the real part
  wz_re_128 = simde_mm_sign_epi16(input_w,*(simde__m128i*)&nr_conjug2[0]);
  wz_re_128 = simde_mm_madd_epi16(wz_re_128,input_z); //Re: (w_re*z_re - w_im*z_im)

  // the imag part
  wz_im_128 = simde_mm_shufflelo_epi16(input_w, SIMDE_MM_SHUFFLE(2,3,0,1));//permutes IQs for the low 64 bits as [I_a0 Q_a1 I_a2 Q_a3]_64bits to [Q_a1 I_a0 Q_a3 I_a2]_64bits
  wz_im_128 = simde_mm_shufflehi_epi16(wz_im_128, SIMDE_MM_SHUFFLE(2,3,0,1));//permutes IQs for the high 64 bits as [I_a0 Q_a1 I_a2 Q_a3]_64bits to [Q_a1 I_a0 Q_a3 I_a2]_64bits
  wz_im_128 = simde_mm_madd_epi16(wz_im_128,input_z);//Im: (w_im*z_re + w_re*z_im)


  xy_re_128 = simde_mm_sub_epi32(xy_re_128, wz_re_128);
  xy_im_128 = simde_mm_sub_epi32(xy_im_128, wz_im_128);
  //print_ints("rx_re:",(int32_t*)&xy_re_128[0]);
  //print_ints("rx_Img:",(int32_t*)&xy_im_128[0]);
  //divide by matrix det and convert back to Q15 before packing
  int sum_det =0;
  for (int k=0; k<4;k++) {
    sum_det += ((((int *)&det)[k])>>2);
    //printf("det_%d = %d log2 =%d \n",k,(((int *)&det[0])[k]),log2_approx(((int *)&det[0])[k]));
    }

  int b = log2_approx(sum_det) - 8;
  if (b > 0) {
    xy_re_128 = simde_mm_srai_epi32(xy_re_128, b);
    xy_im_128 = simde_mm_srai_epi32(xy_im_128, b);
  } else {
    xy_re_128 = simde_mm_slli_epi32(xy_re_128, -b);
    xy_im_128 = simde_mm_slli_epi32(xy_im_128, -b);
  }

  tmp_z0  = simde_mm_unpacklo_epi32(xy_re_128,xy_im_128);
  //print_ints("unpack lo:",&tmp_z0[0]);
  tmp_z1  = simde_mm_unpackhi_epi32(xy_re_128,xy_im_128);
  //print_ints("unpack hi:",&tmp_z1[0]);
  output = simde_mm_packs_epi32(tmp_z0,tmp_z1);

  simde_mm_empty();
  simde_m_empty();
  return(output);
}

/* Zero Forcing Rx function: nr_construct_HhH_elements()
 *
 *
 * */
static void nr_ulsch_construct_HhH_elements(int *conjch00_ch00,
                                            int *conjch01_ch01,
                                            int *conjch11_ch11,
                                            int *conjch10_ch10,//
                                            int *conjch20_ch20,
                                            int *conjch21_ch21,
                                            int *conjch30_ch30,
                                            int *conjch31_ch31,
                                            int *conjch00_ch01,//00_01
                                            int *conjch01_ch00,//01_00
                                            int *conjch10_ch11,//10_11
                                            int *conjch11_ch10,//11_10
                                            int *conjch20_ch21,
                                            int *conjch21_ch20,
                                            int *conjch30_ch31,
                                            int *conjch31_ch30,
                                            int32_t *after_mf_00,
                                            int32_t *after_mf_01,
                                            int32_t *after_mf_10,
                                            int32_t *after_mf_11,
                                            unsigned short nb_rb,
                                            unsigned char symbol)
{
  //This function is used to construct the (H_hermitian * H matrix) matrix elements
  unsigned short rb;
  simde__m128i *conjch00_ch00_128, *conjch01_ch01_128, *conjch11_ch11_128, *conjch10_ch10_128;
  simde__m128i *conjch20_ch20_128, *conjch21_ch21_128, *conjch30_ch30_128, *conjch31_ch31_128;
  simde__m128i *conjch00_ch01_128, *conjch01_ch00_128, *conjch10_ch11_128, *conjch11_ch10_128;
  simde__m128i *conjch20_ch21_128, *conjch21_ch20_128, *conjch30_ch31_128, *conjch31_ch30_128;
  simde__m128i *after_mf_00_128, *after_mf_01_128, *after_mf_10_128, *after_mf_11_128;

  conjch00_ch00_128 = (simde__m128i *)conjch00_ch00;
  conjch01_ch01_128 = (simde__m128i *)conjch01_ch01;
  conjch11_ch11_128 = (simde__m128i *)conjch11_ch11;
  conjch10_ch10_128 = (simde__m128i *)conjch10_ch10;

  conjch20_ch20_128 = (simde__m128i *)conjch20_ch20;
  conjch21_ch21_128 = (simde__m128i *)conjch21_ch21;
  conjch30_ch30_128 = (simde__m128i *)conjch30_ch30;
  conjch31_ch31_128 = (simde__m128i *)conjch31_ch31;

  conjch00_ch01_128 = (simde__m128i *)conjch00_ch01;
  conjch01_ch00_128 = (simde__m128i *)conjch01_ch00;
  conjch10_ch11_128 = (simde__m128i *)conjch10_ch11;
  conjch11_ch10_128 = (simde__m128i *)conjch11_ch10;

  conjch20_ch21_128 = (simde__m128i *)conjch20_ch21;
  conjch21_ch20_128 = (simde__m128i *)conjch21_ch20;
  conjch30_ch31_128 = (simde__m128i *)conjch30_ch31;
  conjch31_ch30_128 = (simde__m128i *)conjch31_ch30;

  after_mf_00_128 = (simde__m128i *)after_mf_00;
  after_mf_01_128 = (simde__m128i *)after_mf_01;
  after_mf_10_128 = (simde__m128i *)after_mf_10;
  after_mf_11_128 = (simde__m128i *)after_mf_11;

  for (rb=0; rb<3*nb_rb; rb++) {

    after_mf_00_128[0] =simde_mm_adds_epi16(conjch00_ch00_128[0],conjch10_ch10_128[0]);//00_00 + 10_10
    if (conjch20_ch20 != NULL) after_mf_00_128[0] =simde_mm_adds_epi16(after_mf_00_128[0],conjch20_ch20_128[0]);
    if (conjch30_ch30 != NULL) after_mf_00_128[0] =simde_mm_adds_epi16(after_mf_00_128[0],conjch30_ch30_128[0]);

    after_mf_11_128[0] =simde_mm_adds_epi16(conjch01_ch01_128[0], conjch11_ch11_128[0]); //01_01 + 11_11
    if (conjch21_ch21 != NULL) after_mf_11_128[0] =simde_mm_adds_epi16(after_mf_11_128[0],conjch21_ch21_128[0]);
    if (conjch31_ch31 != NULL) after_mf_11_128[0] =simde_mm_adds_epi16(after_mf_11_128[0],conjch31_ch31_128[0]);

    after_mf_01_128[0] =simde_mm_adds_epi16(conjch00_ch01_128[0], conjch10_ch11_128[0]);//00_01 + 10_11
    if (conjch20_ch21 != NULL) after_mf_01_128[0] =simde_mm_adds_epi16(after_mf_01_128[0],conjch20_ch21_128[0]);
    if (conjch30_ch31 != NULL) after_mf_01_128[0] =simde_mm_adds_epi16(after_mf_01_128[0],conjch30_ch31_128[0]);

    after_mf_10_128[0] =simde_mm_adds_epi16(conjch01_ch00_128[0], conjch11_ch10_128[0]);//01_00 + 11_10
    if (conjch21_ch20 != NULL) after_mf_10_128[0] =simde_mm_adds_epi16(after_mf_10_128[0],conjch21_ch20_128[0]);
    if (conjch31_ch30 != NULL) after_mf_10_128[0] =simde_mm_adds_epi16(after_mf_10_128[0],conjch31_ch30_128[0]);

#ifdef DEBUG_DLSCH_DEMOD
    if ((rb<=30))
    {
      printf(" \n construct_HhH_elements \n");
      print_shorts("after_mf_00_128:",(int16_t*)&after_mf_00_128[0]);
      print_shorts("after_mf_01_128:",(int16_t*)&after_mf_01_128[0]);
      print_shorts("after_mf_10_128:",(int16_t*)&after_mf_10_128[0]);
      print_shorts("after_mf_11_128:",(int16_t*)&after_mf_11_128[0]);
    }
#endif
    conjch00_ch00_128+=1;
    conjch10_ch10_128+=1;
    conjch01_ch01_128+=1;
    conjch11_ch11_128+=1;

    if (conjch20_ch20 != NULL) conjch20_ch20_128+=1;
    if (conjch21_ch21 != NULL) conjch21_ch21_128+=1;
    if (conjch30_ch30 != NULL) conjch30_ch30_128+=1;
    if (conjch31_ch31 != NULL) conjch31_ch31_128+=1;

    conjch00_ch01_128+=1;
    conjch01_ch00_128+=1;
    conjch10_ch11_128+=1;
    conjch11_ch10_128+=1;

    if (conjch20_ch21 != NULL) conjch20_ch21_128+=1;
    if (conjch21_ch20 != NULL) conjch21_ch20_128+=1;
    if (conjch30_ch31 != NULL) conjch30_ch31_128+=1;
    if (conjch31_ch30 != NULL) conjch31_ch30_128+=1;

    after_mf_00_128 += 1;
    after_mf_01_128 += 1;
    after_mf_10_128 += 1;
    after_mf_11_128 += 1;
  }
  simde_mm_empty();
  simde_m_empty();
}

// MMSE Rx function: nr_ulsch_mmse_2layers()
static uint8_t nr_ulsch_mmse_2layers(NR_DL_FRAME_PARMS *frame_parms,
                                     int **rxdataF_comp,
                                     int **ul_ch_mag,
                                     int **ul_ch_magb,
                                     int **ul_ch_magc,
                                     int **ul_ch_estimates_ext,
                                     unsigned short nb_rb,
                                     unsigned char n_rx,
                                     unsigned char mod_order,
                                     int shift,
                                     unsigned char symbol,
                                     int length,
                                     uint32_t noise_var,
                                     uint32_t buffer_length)
{
  int *ch00, *ch01, *ch10, *ch11;
  int *ch20, *ch30, *ch21, *ch31;
  uint32_t nb_rb_0 = length/12 + ((length%12)?1:0);

  /* we need at least alignment to 16 bytes, let's put 32 to be sure
   * (maybe not necessary but doesn't hurt)
   */
  int32_t conjch00_ch01[12*nb_rb] __attribute__((aligned(32)));
  int32_t conjch01_ch00[12*nb_rb] __attribute__((aligned(32)));
  int32_t conjch10_ch11[12*nb_rb] __attribute__((aligned(32)));
  int32_t conjch11_ch10[12*nb_rb] __attribute__((aligned(32)));
  int32_t conjch00_ch00[12*nb_rb] __attribute__((aligned(32)));
  int32_t conjch01_ch01[12*nb_rb] __attribute__((aligned(32)));
  int32_t conjch10_ch10[12*nb_rb] __attribute__((aligned(32)));
  int32_t conjch11_ch11[12*nb_rb] __attribute__((aligned(32)));
  int32_t conjch20_ch20[12*nb_rb] __attribute__((aligned(32)));
  int32_t conjch21_ch21[12*nb_rb] __attribute__((aligned(32)));
  int32_t conjch30_ch30[12*nb_rb] __attribute__((aligned(32)));
  int32_t conjch31_ch31[12*nb_rb] __attribute__((aligned(32)));
  int32_t conjch20_ch21[12*nb_rb] __attribute__((aligned(32)));
  int32_t conjch30_ch31[12*nb_rb] __attribute__((aligned(32)));
  int32_t conjch21_ch20[12*nb_rb] __attribute__((aligned(32)));
  int32_t conjch31_ch30[12*nb_rb] __attribute__((aligned(32)));

  int32_t af_mf_00[12*nb_rb] __attribute__((aligned(32)));
  int32_t af_mf_01[12*nb_rb] __attribute__((aligned(32)));
  int32_t af_mf_10[12*nb_rb] __attribute__((aligned(32)));
  int32_t af_mf_11[12*nb_rb] __attribute__((aligned(32)));
  int32_t determ_fin[12*nb_rb] __attribute__((aligned(32)));

  switch (n_rx) {
    case 2://
      ch00 = &((int *)ul_ch_estimates_ext)[0 * buffer_length];
      ch01 = &((int *)ul_ch_estimates_ext)[2 * buffer_length];
      ch10 = &((int *)ul_ch_estimates_ext)[1 * buffer_length];
      ch11 = &((int *)ul_ch_estimates_ext)[3 * buffer_length];
      ch20 = NULL;
      ch21 = NULL;
      ch30 = NULL;
      ch31 = NULL;
      break;

    case 4://
      ch00 = &((int *)ul_ch_estimates_ext)[0 * buffer_length];
      ch01 = &((int *)ul_ch_estimates_ext)[4 * buffer_length];
      ch10 = &((int *)ul_ch_estimates_ext)[1 * buffer_length];
      ch11 = &((int *)ul_ch_estimates_ext)[5 * buffer_length];
      ch20 = &((int *)ul_ch_estimates_ext)[2 * buffer_length];
      ch21 = &((int *)ul_ch_estimates_ext)[6 * buffer_length];
      ch30 = &((int *)ul_ch_estimates_ext)[3 * buffer_length];
      ch31 = &((int *)ul_ch_estimates_ext)[7 * buffer_length];
      break;

    default:
      return -1;
      break;
  }

  /* 1- Compute the rx channel matrix after compensation: (1/2^log2_max)x(H_herm x H)
   * for n_rx = 2
   * |conj_H_00       conj_H_10|    | H_00         H_01|   |(conj_H_00xH_00+conj_H_10xH_10)   (conj_H_00xH_01+conj_H_10xH_11)|
   * |                         |  x |                  | = |                                                                 |
   * |conj_H_01       conj_H_11|    | H_10         H_11|   |(conj_H_01xH_00+conj_H_11xH_10)   (conj_H_01xH_01+conj_H_11xH_11)|
   *
   */

  if (n_rx>=2){
    // (1/2^log2_maxh)*conj_H_00xH_00: (1/(64*2))conjH_00*H_00*2^15
    nr_ulsch_conjch0_mult_ch1(ch00,
                        ch00,
                        conjch00_ch00,
                        nb_rb_0,
                        shift);
    // (1/2^log2_maxh)*conj_H_10xH_10: (1/(64*2))conjH_10*H_10*2^15
    nr_ulsch_conjch0_mult_ch1(ch10,
                        ch10,
                        conjch10_ch10,
                        nb_rb_0,
                        shift);
    // conj_H_00xH_01
    nr_ulsch_conjch0_mult_ch1(ch00,
                        ch01,
                        conjch00_ch01,
                        nb_rb_0,
                        shift); // this shift is equal to the channel level log2_maxh
    // conj_H_10xH_11
    nr_ulsch_conjch0_mult_ch1(ch10,
                        ch11,
                        conjch10_ch11,
                        nb_rb_0,
                        shift);
    // conj_H_01xH_01
    nr_ulsch_conjch0_mult_ch1(ch01,
                        ch01,
                        conjch01_ch01,
                        nb_rb_0,
                        shift);
    // conj_H_11xH_11
    nr_ulsch_conjch0_mult_ch1(ch11,
                        ch11,
                        conjch11_ch11,
                        nb_rb_0,
                        shift);
    // conj_H_01xH_00
    nr_ulsch_conjch0_mult_ch1(ch01,
                        ch00,
                        conjch01_ch00,
                        nb_rb_0,
                        shift);
    // conj_H_11xH_10
    nr_ulsch_conjch0_mult_ch1(ch11,
                        ch10,
                        conjch11_ch10,
                        nb_rb_0,
                        shift);
  }
  if (n_rx==4){
    // (1/2^log2_maxh)*conj_H_20xH_20: (1/(64*2*16))conjH_20*H_20*2^15
    nr_ulsch_conjch0_mult_ch1(ch20,
                        ch20,
                        conjch20_ch20,
                        nb_rb_0,
                        shift);

    // (1/2^log2_maxh)*conj_H_30xH_30: (1/(64*2*4))conjH_30*H_30*2^15
    nr_ulsch_conjch0_mult_ch1(ch30,
                        ch30,
                        conjch30_ch30,
                        nb_rb_0,
                        shift);

    // (1/2^log2_maxh)*conj_H_20xH_20: (1/(64*2))conjH_20*H_20*2^15
    nr_ulsch_conjch0_mult_ch1(ch20,
                        ch21,
                        conjch20_ch21,
                        nb_rb_0,
                        shift);

    nr_ulsch_conjch0_mult_ch1(ch30,
                        ch31,
                        conjch30_ch31,
                        nb_rb_0,
                        shift);

    nr_ulsch_conjch0_mult_ch1(ch21,
                        ch21,
                        conjch21_ch21,
                        nb_rb_0,
                        shift);

    nr_ulsch_conjch0_mult_ch1(ch31,
                        ch31,
                        conjch31_ch31,
                        nb_rb_0,
                        shift);

    // (1/2^log2_maxh)*conj_H_20xH_20: (1/(64*2))conjH_20*H_20*2^15
    nr_ulsch_conjch0_mult_ch1(ch21,
                        ch20,
                        conjch21_ch20,
                        nb_rb_0,
                        shift);

    nr_ulsch_conjch0_mult_ch1(ch31,
                        ch30,
                        conjch31_ch30,
                        nb_rb_0,
                        shift);

    nr_ulsch_construct_HhH_elements(conjch00_ch00,
                              conjch01_ch01,
                              conjch11_ch11,
                              conjch10_ch10,//
                              conjch20_ch20,
                              conjch21_ch21,
                              conjch30_ch30,
                              conjch31_ch31,
                              conjch00_ch01,
                              conjch01_ch00,
                              conjch10_ch11,
                              conjch11_ch10,//
                              conjch20_ch21,
                              conjch21_ch20,
                              conjch30_ch31,
                              conjch31_ch30,
                              af_mf_00,
                              af_mf_01,
                              af_mf_10,
                              af_mf_11,
                              nb_rb_0,
                              symbol);
  }
  if (n_rx==2){
    nr_ulsch_construct_HhH_elements(conjch00_ch00,
                              conjch01_ch01,
                              conjch11_ch11,
                              conjch10_ch10,//
                              NULL,
                              NULL,
                              NULL,
                              NULL,
                              conjch00_ch01,
                              conjch01_ch00,
                              conjch10_ch11,
                              conjch11_ch10,//
                              NULL,
                              NULL,
                              NULL,
                              NULL,
                              af_mf_00,
                              af_mf_01,
                              af_mf_10,
                              af_mf_11,
                              nb_rb_0,
                              symbol);
  }

  // Add noise_var such that: H^h * H + noise_var * I
  if (noise_var != 0) {
    simde__m128i nvar_128i = simde_mm_set1_epi32(noise_var);
    simde__m128i *af_mf_00_128i = (simde__m128i *)af_mf_00;
    simde__m128i *af_mf_11_128i = (simde__m128i *)af_mf_11;
    for (int k = 0; k < 3 * nb_rb_0; k++) {
      af_mf_00_128i[0] = simde_mm_add_epi32(af_mf_00_128i[0], nvar_128i);
      af_mf_11_128i[0] = simde_mm_add_epi32(af_mf_11_128i[0], nvar_128i);
      af_mf_00_128i++;
      af_mf_11_128i++;
    }
  }

  //det_HhH = ad -bc
  nr_ulsch_det_HhH(af_mf_00,//a
             af_mf_01,//b
             af_mf_10,//c
             af_mf_11,//d
             determ_fin,
             nb_rb_0,
             symbol,
             shift);
  /* 2- Compute the channel matrix inversion **********************************
   *
     *    |(conj_H_00xH_00+conj_H_10xH_10)   (conj_H_00xH_01+conj_H_10xH_11)|
     * A= |                                                                 |
     *    |(conj_H_01xH_00+conj_H_11xH_10)   (conj_H_01xH_01+conj_H_11xH_11)|
     *
     *
     *
     *inv(A) =(1/det)*[d  -b
     *                 -c  a]
     *
     *
     **************************************************************************/
  simde__m128i *ul_ch_mag128_0 = NULL, *ul_ch_mag128b_0 = NULL, *ul_ch_mag128c_0 = NULL; // Layer 0
  simde__m128i *ul_ch_mag128_1 = NULL, *ul_ch_mag128b_1 = NULL, *ul_ch_mag128c_1 = NULL; // Layer 1
  simde__m128i mmtmpD0, mmtmpD1, mmtmpD2, mmtmpD3;
  simde__m128i QAM_amp128 = {0}, QAM_amp128b = {0}, QAM_amp128c = {0};

  simde__m128i *determ_fin_128 = (simde__m128i *)&determ_fin[0];

  simde__m128i *after_mf_a_128 = (simde__m128i *)af_mf_00;
  simde__m128i *after_mf_b_128 = (simde__m128i *)af_mf_01;
  simde__m128i *after_mf_c_128 = (simde__m128i *)af_mf_10;
  simde__m128i *after_mf_d_128 = (simde__m128i *)af_mf_11;
  
  simde__m128i *rxdataF_comp128_0 = (simde__m128i *)&rxdataF_comp[0][symbol * buffer_length];
  simde__m128i *rxdataF_comp128_1 = (simde__m128i *)&rxdataF_comp[n_rx][symbol * buffer_length];

  if (mod_order > 2) {
    if (mod_order == 4) {
      QAM_amp128 = simde_mm_set1_epi16(QAM16_n1); // 2/sqrt(10)
      QAM_amp128b = simde_mm_setzero_si128();
      QAM_amp128c = simde_mm_setzero_si128();
    } else if (mod_order == 6) {
      QAM_amp128 = simde_mm_set1_epi16(QAM64_n1); // 4/sqrt{42}
      QAM_amp128b = simde_mm_set1_epi16(QAM64_n2); // 2/sqrt{42}
      QAM_amp128c = simde_mm_setzero_si128();
    } else if (mod_order == 8) {
      QAM_amp128 =  simde_mm_set1_epi16(QAM256_n1);
      QAM_amp128b = simde_mm_set1_epi16(QAM256_n2);
      QAM_amp128c = simde_mm_set1_epi16(QAM256_n3);
    }
    ul_ch_mag128_0  = (simde__m128i *) &ul_ch_mag[0];
    ul_ch_mag128b_0 = (simde__m128i *)&ul_ch_magb[0];
    ul_ch_mag128c_0 = (simde__m128i *)&ul_ch_magc[0];
    ul_ch_mag128_1  = (simde__m128i *) &((int *)ul_ch_mag)[1 * buffer_length];
    ul_ch_mag128b_1 = (simde__m128i *)&((int *)ul_ch_magb)[1 * buffer_length];
    ul_ch_mag128c_1 = (simde__m128i *)&((int *)ul_ch_magc)[1 * buffer_length];
  }

  for (int rb = 0; rb < 3 * nb_rb_0; rb++) {

    // Magnitude computation
    if (mod_order > 2) {

      int sum_det = 0;
      for (int k = 0; k < 4; k++) {
        sum_det += ((((int *)&determ_fin_128[0])[k]) >> 2);
      }

      int b = log2_approx(sum_det) - 8;
      if (b > 0) {
        mmtmpD2 = simde_mm_srai_epi32(determ_fin_128[0], b);
      } else {
        mmtmpD2 = simde_mm_slli_epi32(determ_fin_128[0], -b);
      }
      mmtmpD3 = simde_mm_unpacklo_epi32(mmtmpD2, mmtmpD2);
      mmtmpD2 = simde_mm_unpackhi_epi32(mmtmpD2, mmtmpD2);
      mmtmpD2 = simde_mm_packs_epi32(mmtmpD3, mmtmpD2);

      // Layer 0
      ul_ch_mag128_0[0] = mmtmpD2;
      ul_ch_mag128b_0[0] = mmtmpD2;
      ul_ch_mag128c_0[0] = mmtmpD2;
      ul_ch_mag128_0[0] = simde_mm_mulhi_epi16(ul_ch_mag128_0[0], QAM_amp128);
      ul_ch_mag128_0[0] = simde_mm_slli_epi16(ul_ch_mag128_0[0], 1);
      ul_ch_mag128b_0[0] = simde_mm_mulhi_epi16(ul_ch_mag128b_0[0], QAM_amp128b);
      ul_ch_mag128b_0[0] = simde_mm_slli_epi16(ul_ch_mag128b_0[0], 1);
      ul_ch_mag128c_0[0] = simde_mm_mulhi_epi16(ul_ch_mag128c_0[0], QAM_amp128c);
      ul_ch_mag128c_0[0] = simde_mm_slli_epi16(ul_ch_mag128c_0[0], 1);

      // Layer 1
      ul_ch_mag128_1[0] = mmtmpD2;
      ul_ch_mag128b_1[0] = mmtmpD2;
      ul_ch_mag128c_1[0] = mmtmpD2;
      ul_ch_mag128_1[0] = simde_mm_mulhi_epi16(ul_ch_mag128_1[0], QAM_amp128);
      ul_ch_mag128_1[0] = simde_mm_slli_epi16(ul_ch_mag128_1[0], 1);
      ul_ch_mag128b_1[0] = simde_mm_mulhi_epi16(ul_ch_mag128b_1[0], QAM_amp128b);
      ul_ch_mag128b_1[0] = simde_mm_slli_epi16(ul_ch_mag128b_1[0], 1);
      ul_ch_mag128c_1[0] = simde_mm_mulhi_epi16(ul_ch_mag128c_1[0], QAM_amp128c);
      ul_ch_mag128c_1[0] = simde_mm_slli_epi16(ul_ch_mag128c_1[0], 1);
    }

    // multiply by channel Inv
    //rxdataF_zf128_0 = rxdataF_comp128_0*d - b*rxdataF_comp128_1
    //rxdataF_zf128_1 = rxdataF_comp128_1*a - c*rxdataF_comp128_0
    //printf("layer_1 \n");
    mmtmpD0 = nr_ulsch_comp_muli_sum(rxdataF_comp128_0[0],
                               after_mf_d_128[0],
                               rxdataF_comp128_1[0],
                               after_mf_b_128[0],
                               determ_fin_128[0]);

    //printf("layer_2 \n");
    mmtmpD1 = nr_ulsch_comp_muli_sum(rxdataF_comp128_1[0],
                               after_mf_a_128[0],
                               rxdataF_comp128_0[0],
                               after_mf_c_128[0],
                               determ_fin_128[0]);

    rxdataF_comp128_0[0] = mmtmpD0;
    rxdataF_comp128_1[0] = mmtmpD1;

#ifdef DEBUG_DLSCH_DEMOD
    printf("\n Rx signal after ZF l%d rb%d\n",symbol,rb);
    print_shorts(" Rx layer 1:",(int16_t*)&rxdataF_comp128_0[0]);
    print_shorts(" Rx layer 2:",(int16_t*)&rxdataF_comp128_1[0]);
#endif
    determ_fin_128 += 1;
    ul_ch_mag128_0 += 1;
    ul_ch_mag128_1 += 1;
    ul_ch_mag128b_0 += 1;
    ul_ch_mag128b_1 += 1;
    ul_ch_mag128c_0 += 1;
    ul_ch_mag128c_1 += 1;
    rxdataF_comp128_0 += 1;
    rxdataF_comp128_1 += 1;
    after_mf_a_128 += 1;
    after_mf_b_128 += 1;
    after_mf_c_128 += 1;
    after_mf_d_128 += 1;
  }
  simde_mm_empty();
  simde_m_empty();
   return(0);
}

static void inner_rx (PHY_VARS_gNB *gNB,
                      int ulsch_id,
                      int frame,
                      int slot,
                      NR_DL_FRAME_PARMS *frame_parms,
                      NR_gNB_PUSCH *pusch_vars, 
                      nfapi_nr_pusch_pdu_t *rel15_ul,
                      c16_t **rxF, 
                      c16_t **ul_ch, 
                      int16_t **llr,
                      int soffset,
                      int length, 
                      int symbol,
                      int output_shift,
                      uint32_t nvar,
                      c16_t *rxFext_slot,
                      c16_t *chFext_slot,
                      int start_symbol)
{
  int nb_layer = rel15_ul->nrOfLayers;
  int nb_rx_ant = frame_parms->nb_antennas_rx;
  int dmrs_symbol_flag = (rel15_ul->ul_dmrs_symb_pos >> symbol) & 0x01;
  int buffer_length = (rel15_ul->rb_size * NR_NB_SC_PER_RB + 15) & ~15;
  c16_t rxFext[nb_rx_ant][buffer_length] __attribute__((aligned(32)));
  c16_t chFext[nb_layer][nb_rx_ant][buffer_length] __attribute__((aligned(32)));

  memset(rxFext, 0, sizeof(c16_t) * nb_rx_ant * buffer_length);
  memset(chFext, 0, sizeof(c16_t) * nb_layer * nb_rx_ant* buffer_length);
  
  for (int aarx = 0; aarx < nb_rx_ant; aarx++) {
    for (int aatx = 0; aatx < nb_layer; aatx++) {
      nr_ulsch_extract_rbs(rxF[aarx],
                            (c16_t *)pusch_vars->ul_ch_estimates[aatx * nb_rx_ant + aarx],
                            rxFext[aarx],
                            chFext[aatx][aarx],
                            soffset+(symbol * frame_parms->ofdm_symbol_size),
                            pusch_vars->dmrs_symbol * frame_parms->ofdm_symbol_size,
                            aarx,
                            dmrs_symbol_flag, 
                            rel15_ul,
                            frame_parms);
       //NI Modifications: 
       // assume Tx and Rx = 1
       int symbol_offset = 0;
       for (int idx = start_symbol; idx < symbol; idx++)
       {symbol_offset  += gNB->pusch_vars[ulsch_id].ul_valid_re_per_slot[idx];}
#ifdef DEBUG_RX_FD_EXT_TRAD_SLOT_TO_FILE
      copy_c16_memory_to_c16_memory (rxFext_slot, symbol_offset, rxFext[aarx], 0, gNB->pusch_vars[ulsch_id].ul_valid_re_per_slot[symbol]);
#endif
#ifdef DEPUG_PUSCH_CH_EST_TRAD_TO_FILE
      copy_c16_memory_to_c16_memory (chFext_slot, symbol_offset, chFext[aatx][aarx], 0, gNB->pusch_vars[ulsch_id].ul_valid_re_per_slot[symbol]);
#endif
    }
  }
  c16_t rho[nb_layer][nb_layer][buffer_length] __attribute__((aligned(32)));
  c16_t rxF_ch_maga  [nb_layer][buffer_length] __attribute__((aligned(32)));
  c16_t rxF_ch_magb  [nb_layer][buffer_length] __attribute__((aligned(32)));
  c16_t rxF_ch_magc  [nb_layer][buffer_length] __attribute__((aligned(32)));

  memset(rho, 0, sizeof(c16_t) * nb_layer * nb_layer* buffer_length);
  memset(rxF_ch_maga, 0, sizeof(c16_t) * nb_layer * buffer_length);
  memset(rxF_ch_magb, 0, sizeof(c16_t) * nb_layer * buffer_length);
  memset(rxF_ch_magc, 0, sizeof(c16_t) * nb_layer * buffer_length);
  for (int i = 0; i < nb_layer; i++)
    memset(&pusch_vars->rxdataF_comp[i*nb_rx_ant][symbol * buffer_length], 0, sizeof(int32_t) * buffer_length);
  
  // write extracted Rx FD data to files
  // assume rel15_ul->nrOfLayers =1, nb_rx_ant = 1
  int debug_rx_fd_ext_data = 0; // 0: No, 1: Yes
  if (debug_rx_fd_ext_data ==1) {
    char prefix_rx_fd [200] = "/home/agaber/workarea/oai_rx_data/rx_fd_";
    char symbol_nr [4];
    char* rx_fd_file_name = get_file_name_slot_w_timestamp(filename, prefix_rx_fd,
                                                      frame,
                                                      ulsch_id,
                                                      slot,
                                                      sprintf(symbol_nr, "%d", symbol));
    write_c16_data_to_file((c16_t*)rxFext, rel15_ul->rb_size * NR_NB_SC_PER_RB, rx_fd_file_name);
  }
  
  // write extracted channel estimates to files
  // assume rel15_ul->nrOfLayers =1, nb_rx_ant = 1
  int debug_ch_est_ext_data = 0; // 0: No, 1: Yes
  if (debug_ch_est_ext_data ==1) {
    char prefix_ch_est [200] = "/home/agaber/workarea/oai_rx_data/ch_est_";
    char symbol_nr_ch [4]; 
    char* ch_est_file_name = get_file_name_slot_w_timestamp(filename, prefix_ch_est,
                                                       frame,
                                                       ulsch_id, slot,
                                                       sprintf(symbol_nr_ch, "%d", symbol));
    write_c16_data_to_file((c16_t*)chFext, rel15_ul->rb_size * NR_NB_SC_PER_RB, ch_est_file_name);
 }
  /*
  printf("Symbol %d\n", symbol);
  printf("PUSCH real %d, imag %d\n",rxFext[0][100].r,rxFext[0][100].i);
  printf("Ch Est real %d, imag %d\n",chFext[0][0][100].r,chFext[0][0][100].i);
  */
 /*
  for (int i =0; i< 10;i++) {
    printf("PUSCH real %d, imag %d\n",rxFext[0][i].r,rxFext[0][i].i);
    printf("Ch Est real %d, imag %d\n",chFext[0][0][i].r,chFext[0][0][i].i);
  }
  */
  //printf("ulsch_id %d, slot %d, symbol %d, nb_layer %d, nb_rx_ant %d, qam %d \n", ulsch_id, slot, symbol, nb_layer, nb_rx_ant, rel15_ul->qam_mod_order);
  //printf("buffer_length %d, rb %d, dmrs_symbol_flag %d, soffset %d, length %d\n", buffer_length, rel15_ul->rb_size, dmrs_symbol_flag, soffset, length);
  
  nr_ulsch_channel_compensation((c16_t*)rxFext,
                                (c16_t*)chFext,
                                (c16_t*)rxF_ch_maga,
                                (c16_t*)rxF_ch_magb,
                                (c16_t*)rxF_ch_magc,
                                pusch_vars->rxdataF_comp,
                                (nb_layer == 1) ? NULL : (c16_t*)rho,
                                frame_parms,
                                rel15_ul,
                                symbol,
                                buffer_length,
                                output_shift);

  if (nb_layer == 1 && rel15_ul->transform_precoding == transformPrecoder_enabled && rel15_ul->qam_mod_order <= 6) {
    if (rel15_ul->qam_mod_order > 2)
      nr_freq_equalization(frame_parms,
                          &pusch_vars->rxdataF_comp[0][symbol * buffer_length],
                          (int *)rxF_ch_maga,
                          (int *)rxF_ch_magb,
                          symbol,
                          pusch_vars->ul_valid_re_per_slot[symbol],
                          rel15_ul->qam_mod_order);
    nr_idft_new(&pusch_vars->rxdataF_comp[0][symbol * buffer_length], pusch_vars->ul_valid_re_per_slot[symbol]);
  }
  if (rel15_ul->pdu_bit_map & PUSCH_PDU_BITMAP_PUSCH_PTRS) {
    nr_pusch_ptrs_processing(gNB,
                             frame_parms,
                             rel15_ul,
                             ulsch_id,
                             slot,
                             symbol,
                             buffer_length);
    pusch_vars->ul_valid_re_per_slot[symbol] -= pusch_vars->ptrs_re_per_slot;
  }

  if (nb_layer == 2) {
    if (rel15_ul->qam_mod_order < 6) {
      nr_ulsch_compute_ML_llr(pusch_vars,
                              symbol,
                              (c16_t*)&pusch_vars->rxdataF_comp[0][symbol * buffer_length],
                              (c16_t*)&pusch_vars->rxdataF_comp[nb_rx_ant][symbol * buffer_length],
                              rxF_ch_maga[0],
                              rxF_ch_maga[1],
                              (c16_t*)&llr[0][pusch_vars->llr_offset[symbol]],
                              (c16_t*)&llr[1][pusch_vars->llr_offset[symbol]],
                              rho[0][1],
                              rho[1][0],
                              pusch_vars->ul_valid_re_per_slot[symbol],
                              rel15_ul->qam_mod_order);
    }
    else {
      nr_ulsch_mmse_2layers(frame_parms,
                            (int32_t **)pusch_vars->rxdataF_comp,
                            (int **)rxF_ch_maga, 
                            (int **)rxF_ch_magb, 
                            (int **)rxF_ch_magc, 
                            (int **)chFext, 
                            rel15_ul->rb_size,
                            frame_parms->nb_antennas_rx,
                            rel15_ul->qam_mod_order,
                            pusch_vars->log2_maxh,
                            symbol,
                            pusch_vars->ul_valid_re_per_slot[symbol],
                            nvar,
                            buffer_length);
    }
  }
  if (nb_layer != 2 || rel15_ul->qam_mod_order >= 6) {
    for (int aatx = 0; aatx < nb_layer; aatx++) 
      nr_ulsch_compute_llr((int32_t*)&pusch_vars->rxdataF_comp[aatx * nb_rx_ant][symbol * buffer_length],
                          (int32_t*)rxF_ch_maga[aatx],
                          (int32_t*)rxF_ch_magb[aatx],
                          (int32_t*)rxF_ch_magc[aatx],
                          &llr[aatx][pusch_vars->llr_offset[symbol]],
                          pusch_vars->ul_valid_re_per_slot[symbol],
                          symbol,
                          rel15_ul->qam_mod_order);
  }
}

// Extract LLRS per symbol based on its type, filter out DMRS REs + Select LLRs based on QAM order
static void nr_ulsch_extract_llrs_per_symbol(float *outputData,
                                   int16_t *llrs_neural_pusch_slot,
                                   int offset_all,
                                   int offset_ext,
                                   int numLLRs_nueral_rx,
                                   int is_dmrs_symbol,
                                   nfapi_nr_pusch_pdu_t *pusch_pdu,
                                   NR_DL_FRAME_PARMS *frame_parms,
                                   float *llrs_neural_pusch_slot_debug_mem,
                                   float llrs_scaling_factor)
{
  uint8_t delta = 0;
  int start_re = (frame_parms->first_carrier_offset + (pusch_pdu->rb_start + pusch_pdu->bwp_start) * NR_NB_SC_PER_RB)%frame_parms->ofdm_symbol_size;
  int nb_re_pusch = NR_NB_SC_PER_RB * pusch_pdu->rb_size;
  int qam_order   = pusch_pdu->qam_mod_order;
  int16_t *llrs_ext   = &llrs_neural_pusch_slot[offset_ext];

#ifdef DEBUG_LLRs_EXT_SLOT_NEURAL_RX_TO_FILE
  float *llrs_ext_debug  = &llrs_neural_pusch_slot_debug_mem[offset_ext];
#endif

  // Assume number of layers = 1
  if (is_dmrs_symbol == 0) {
      for (int i = 0; i< (nb_re_pusch); i++){
          for (int n = 0; n< (qam_order); n++){
            llrs_ext[i* qam_order + n] = (int16_t)(llrs_scaling_factor * outputData[offset_all+i*numLLRs_nueral_rx + n]);
            
#ifdef DEBUG_LLRs_EXT_SLOT_NEURAL_RX_TO_FILE
            // for debug purpose
            llrs_ext_debug[i* qam_order + n] = outputData[offset_all+i*numLLRs_nueral_rx + n];
#endif
          }
      }
      } 
  else if (pusch_pdu->dmrs_config_type == pusch_dmrs_type1) // 6 REs / PRB
    { AssertFatal(delta == 0 || delta == 1, "Illegal delta %d\n",delta);
      if (start_re + nb_re_pusch < frame_parms->ofdm_symbol_size) {
        int idx = 0;
        for (int i = 1 - delta; i < (nb_re_pusch); i+=2){
            for (int n = 0; n< (qam_order); n++){
            llrs_ext[idx*qam_order + n] = (int16_t)(llrs_scaling_factor * outputData[offset_all+i*numLLRs_nueral_rx + n]);
#ifdef DEBUG_LLRs_EXT_SLOT_NEURAL_RX_TO_FILE
            // for debug purpose
            llrs_ext_debug[idx* qam_order + n] = outputData[offset_all+i*numLLRs_nueral_rx + n];
#endif
            }
            idx++;
        }
      }
    else // handle the two pieces around DC
      { printf ("\n Error: This case of N PRB is not yet tested \n");
        printf("start_re %d + nb_re_pusch %d  = %d, should be < ofdm_symbol_size %d\n", start_re, nb_re_pusch, start_re + nb_re_pusch, frame_parms->ofdm_symbol_size);}
      }
 
  else if (pusch_pdu->dmrs_config_type == pusch_dmrs_type2)  // 8 REs / PRB
    { printf ("\n Error: pusch_dmrs_type2 is not yet supported by neural receiver\n");} 
  }

// Extract LLRs per slot from resulting LLRs slot grid from neural receiver 
//NI Modifications
static void nr_ulsch_extract_llrs_per_slot (PHY_VARS_gNB *gNB,
                      int ulsch_id,
                      int slot,
                      NR_DL_FRAME_PARMS *frame_parms,
                      NR_gNB_PUSCH *pusch_vars, 
                      nfapi_nr_pusch_pdu_t *rel15_ul,
                      float *outputData,
                      int16_t *llrs_neural_pusch_slot,
                      u_int8_t numLLRs_nueral_rx,
                      float *llrs_neural_pusch_slot_debug_mem,
                      float llrs_scaling_factor)
{
  //int nb_layer = rel15_ul->nrOfLayers;
  //int nb_rx_ant = frame_parms->nb_antennas_rx;
  int nb_re_pusch = NR_NB_SC_PER_RB * rel15_ul->rb_size;
  
  // assume Tx and Rx = 1
  int offset_all  = 0;
  for(uint8_t symbol = rel15_ul->start_symbol_index; 
      symbol < (rel15_ul->start_symbol_index + rel15_ul->nr_of_symbols); symbol++) {
    int dmrs_symbol_flag = (rel15_ul->ul_dmrs_symb_pos >> symbol) & 0x01;
    if (dmrs_symbol_flag == 1) 
    {
      if ((rel15_ul->ul_dmrs_symb_pos >> ((symbol + 1) % frame_parms->symbols_per_slot)) & 0x01)
        AssertFatal(1==0,"Double DMRS configuration is not yet supported\n");
      gNB->pusch_vars[ulsch_id].dmrs_symbol = symbol;
    }
    if (gNB->pusch_vars[ulsch_id].ul_valid_re_per_slot[symbol] == 0) 
      continue;
    offset_all = symbol * nb_re_pusch * numLLRs_nueral_rx; // neural receiver provides the whole LLRs slot grid including DMRs also
  //for (int aarx = 0; aarx < nb_rx_ant; aarx++) {
    //for (int aatx = 0; aatx < nb_layer; aatx++) {
      nr_ulsch_extract_llrs_per_symbol (outputData,
                                        llrs_neural_pusch_slot,
                                        offset_all,
                                        pusch_vars->llr_offset[symbol],
                                        numLLRs_nueral_rx,
                                        dmrs_symbol_flag,
                                        rel15_ul,
                                        frame_parms,
                                        llrs_neural_pusch_slot_debug_mem,
                                        llrs_scaling_factor);
    //}
  //}
  }
}

//NI Modifications
static void nr_pusch_slot_neural_processing(void *arg)
{
  puschSymbolProc_t *rdata=(puschSymbolProc_t*)arg;
  PHY_VARS_gNB *gNB = rdata->gNB;
  NR_DL_FRAME_PARMS *frame_parms = rdata->frame_parms;
  nfapi_nr_pusch_pdu_t *rel15_ul = rdata->rel15_ul;
  int ulsch_id = rdata->ulsch_id;
  int slot = rdata->slot;
  int frame = rdata->frame;
  NR_gNB_PUSCH *pusch_vars = &gNB->pusch_vars[ulsch_id];
  
  int nb_layer = rel15_ul->nrOfLayers;
  int nb_rx_ant = frame_parms->nb_antennas_rx;
  int buffer_length = (rel15_ul->rb_size * NR_NB_SC_PER_RB + 15) & ~15;
  int numSymbols = rdata->numSymbols; 


  // get Time Stamp to measure time for memory initlization
  if (enable_print_elapsed_time_per_operation)
    mem_init_start_time = get_nanos(); 

  // memory to store extracted PUSCH data only
  c16_t rxFext_slot[nb_rx_ant*numSymbols*buffer_length] __attribute__((aligned(32)));
  memset(rxFext_slot, 0, sizeof(c16_t) * nb_rx_ant*numSymbols*buffer_length);
  // memory to store slot grid with channel coefficients only, other REs are filled with zeros
  c16_t chFext_slot[nb_layer*nb_rx_ant*numSymbols*buffer_length] __attribute__((aligned(32)));
  memset(chFext_slot, 0, sizeof(c16_t) * nb_layer*nb_rx_ant*numSymbols*buffer_length);
  // memory to store extracted LLRs from traditional receiver
  int16_t llrs_traditional_rx_slot_mem[nb_layer * nb_rx_ant * numSymbols * buffer_length * rel15_ul->qam_mod_order] __attribute__((aligned(16)));
  memset(llrs_traditional_rx_slot_mem, 0, sizeof(int16_t) * nb_layer * nb_rx_ant * numSymbols * buffer_length * rel15_ul->qam_mod_order);
  // memory to store LLRs from neural receiver after extract valid LLRs for debug purposes, remember:
    // DMRS REs are filled with dummy values
    // Number of LLRs per each PUSCH RE is equal to max qam order that the neural network is supporting, filtering the extra LLRs is required. 
  float llrs_neural_pusch_slot_debug_mem[nb_layer * nb_rx_ant * numSymbols * buffer_length * rel15_ul->qam_mod_order] __attribute__((aligned(32)));
  memset(llrs_neural_pusch_slot_debug_mem, 0, sizeof(float) * nb_layer * nb_rx_ant * numSymbols * buffer_length * rel15_ul->qam_mod_order);
  // memory to store extracted LLRs from neural receiver based on rel15_ul->qam_mod_order and scaled from float to integer
  int16_t llrs_neural_pusch_slot_mem[nb_layer * nb_rx_ant * numSymbols * buffer_length * rel15_ul->qam_mod_order] __attribute__((aligned(16)));
  memset(llrs_neural_pusch_slot_mem, 0, sizeof(int16_t) * nb_layer * nb_rx_ant * numSymbols * buffer_length * rel15_ul->qam_mod_order);
  
  // create memories for scrambled LLRs 
  // memory to store scrambled LLRs from traditional receiver
  int16_t llrs_unscrambled_trad_rx_slot_mem[nb_layer * nb_rx_ant * numSymbols * buffer_length * rel15_ul->qam_mod_order] __attribute__((aligned(16)));
  memset(llrs_unscrambled_trad_rx_slot_mem, 0, sizeof(int16_t) * nb_layer * nb_rx_ant * numSymbols * buffer_length * rel15_ul->qam_mod_order);
  // memory to store scrambled LLRs from neural receiver
  int16_t llrs_unscrambled_neural_rx_slot_mem[nb_layer * nb_rx_ant * numSymbols * buffer_length * rel15_ul->qam_mod_order] __attribute__((aligned(16)));
  memset(llrs_unscrambled_neural_rx_slot_mem, 0, sizeof(int16_t) * nb_layer * nb_rx_ant * numSymbols * buffer_length * rel15_ul->qam_mod_order);

// get Time Stamp
  if (enable_print_elapsed_time_per_operation) {
    mem_init_end_time = get_nanos();// get the time after the function call
    printf("Memories init took %ld us \n", (mem_init_end_time- mem_init_start_time)/1000);
  }

  // time for RBs extraction
  if(enable_print_elapsed_time_per_operation) mem_init_start_time = get_nanos();

  for (int symbol = rdata->startSymbol; symbol < rdata->startSymbol+rdata->numSymbols; symbol++) {
  int soffset_i = (slot&3)*frame_parms->symbols_per_slot*frame_parms->ofdm_symbol_size;
  nr_ulsch_extract_rbs_per_slot(gNB,
            frame_parms,
            pusch_vars, 
            rel15_ul,
            gNB->common_vars.rxdataF, 
            (c16_t**)gNB->pusch_vars[ulsch_id].ul_ch_estimates, 
            soffset_i,
            symbol, 
            rdata->rxFext_slot_mem);
  }
  if(enable_print_elapsed_time_per_operation) {
    mem_init_end_time = get_nanos();// get the time after the function call
    printf("ULSCH RB Slot ext took %ld us \n", (mem_init_end_time- mem_init_start_time)/1000);}

//NI Modifications 
//-----------------------------------------------------
//-- Execute neural receiver
//-----------------------------------------------------
// given: 
// DMRS Grid: rdata->pusch_dmrs_slot_mem
// Channel Estimates Grid: rdata->pusch_ch_est_dmrs_pos_slot_mem
// Rx FD Data Grid: rxFext_slot_mem
// Scale DMRS with 1/0x7FFF (int16 value range)

  //return_code = clock_gettime(CLOCK_MONOTONIC_RAW, &ts1);
  //if (return_code == -1)
  //{
  //  printf("Failed to obtain timestamp. errno = %i: %s\n", errno, 
  //  strerror(errno));
  //}
  
  // improve it to do the for loop on DMRS symbols only where the channel estimates are located.
  int channel_est_len = 0;
  int chn_est_sum = 0;
  // Get channel scaling
  for (int i = 0; i < (rel15_ul->rb_size * NR_NB_SC_PER_RB * numSymbols * nb_layer); i++) {
    if (rdata->pusch_ch_est_dmrs_pos_slot_mem[i].r != 0 || rdata->pusch_ch_est_dmrs_pos_slot_mem[i].i != 0) {
      channel_est_len++;
      chn_est_sum += c16amp2(rdata->pusch_ch_est_dmrs_pos_slot_mem[i]);
    }
  }

  if (chn_est_sum != 0 || channel_est_len !=0)
    chn_est_based_scale_factor = 1.0/sqrt((double)(chn_est_sum/channel_est_len));

  // measure the time of input data scaling
  if(enable_print_elapsed_time_per_operation) 
    mem_init_start_time = get_nanos();

  int idxSrc = 0, idxDst;
  for(int d1=0; d1<dims_in[0]; d1++) { // nTTI
    for(int d2=0; d2<dims_in[1]; d2++) { // nSymbol
      for(int d3=0; d3<dims_in[2]; d3++) { // nSubCarr
        //for(int d4=0; d4<dims_in[3]; d4++) { // IQ Part
          idxDst = d1*dims_in[1]*dims_in[2]*dims_in[3]
                 + d2*dims_in[2]*dims_in[3]
                 + d3*dims_in[3];
                 //+ d4;
          rx_fd_iq_data[idxDst]         = chn_est_based_scale_factor * rdata->rxFext_slot_mem[idxSrc].r;
          tx_pilot_iq_data[idxDst]      = rdata->pusch_dmrs_slot_mem[idxSrc].r / 32767.0;
          channel_est_iq_data[idxDst]   = chn_est_based_scale_factor * rdata->pusch_ch_est_dmrs_pos_slot_mem[idxSrc].r;          
          rx_fd_iq_data[idxDst+1]       = chn_est_based_scale_factor * rdata->rxFext_slot_mem[idxSrc].i;
          tx_pilot_iq_data[idxDst+1]    = rdata->pusch_dmrs_slot_mem[idxSrc].i / 32767.0;
          channel_est_iq_data[idxDst+1] = chn_est_based_scale_factor * rdata->pusch_ch_est_dmrs_pos_slot_mem[idxSrc].i;          
          idxSrc++;
        //}
      }    
    }  
  }

  if(enable_print_elapsed_time_per_operation) {
    mem_init_end_time = get_nanos();
    printf("Scaling ULSCH FD + CH RB Slot took %ld us \n", (mem_init_end_time- mem_init_start_time)/1000);}

  //if(frame == 0 || frame == 513) {
  //  captureData=true;
  //}
  //else {captureData=false;}

// write extracted Rx FD data to files
#ifdef DEBUG_RX_FD_SLOT_INT16_TO_FILE
  if(captureData) {
    strcpy(prefix_filename, "./support_lti_6g_sw/testbenches/oai_record_data/rx_fd_slot_");
    char* rx_fd_slot_file_name = get_file_name_slot_w_timestamp(filename, prefix_filename,
                                                           frame,
                                                           ulsch_id,
                                                           slot,
                                                           "INT16");
    write_c16_data_to_file((c16_t*)(&(rdata->rxFext_slot_mem[0])),
                               rel15_ul->rb_size * NR_NB_SC_PER_RB * numSymbols,
                               rx_fd_slot_file_name);
      }
#endif


// Get Time Stamp for T-tracer messages
get_time_stamp_usec(trace_time_stamp_neural_str);
// trace_time_stamp_neural_str = 8 bytes timestamp = YYYYMMDD
//                      + 9 bytes timestamp = HHMMSSMMM

// Log GNB_PHY_UL_FD_PUSCH_IQ using T-Tracer if activated
// FORMAT = int,frame : int,slot : int,datetime_yyyymmdd : int,datetime_hhmmssmmm : 
// int,frame_type : int,freq_range : int,subcarrier_spacing : int,cyclic_prefix : int,symbols_per_slot : 
// int,Nid_cell : int,rnti : 
// int,rb_size : int,rb_start : int,start_symbol_index : int,nr_of_symbols : 
// int,qam_mod_order : int,mcs_index : int,mcs_table : int,nrOfLayers : 
// int,transform_precoding : int,dmrs_config_type : int,ul_dmrs_symb_pos :  int,number_dmrs_symbols : int,dmrs_port : int,dmrs_nscid : 
// int,nb_antennas_rx : int,number_of_bits : buffer,data

  int dmrs_port = get_dmrs_port(0,rel15_ul->dmrs_ports);
  
  T(T_GNB_PHY_UL_FD_PUSCH_IQ, 
    T_INT((int)frame), 
    T_INT((int)slot), 
    T_INT((int)split_time_stamp_and_convert_to_int(trace_time_stamp_neural_str,0, 8)), 
    T_INT((int)split_time_stamp_and_convert_to_int(trace_time_stamp_neural_str,8, 9)), 
    T_INT((int)frame_parms->frame_type), // Frame type (0 FDD, 1 TDD)  frame_structure
    T_INT((int)frame_parms->freq_range), // Frequency range (0 FR1, 1 FR2)
    T_INT((int)rel15_ul->subcarrier_spacing), // Subcarrier spacing (0 15kHz, 1 30kHz, 2 60kHz)
    T_INT((int)rel15_ul->cyclic_prefix), // Normal or extended prefix (0 normal, 1 extended)
    T_INT((int)frame_parms->symbols_per_slot), // Number of symbols per slot
    T_INT((int)frame_parms->Nid_cell),
    T_INT((int)rel15_ul->rnti),
    T_INT((int)rel15_ul->rb_size), 
    T_INT((int)rel15_ul->rb_start),
    T_INT((int)rel15_ul->start_symbol_index), //start_ofdm_symbol
    T_INT((int)rel15_ul->nr_of_symbols),  //num_ofdm_symbols
    T_INT((int)rel15_ul->qam_mod_order),  //modulation
    T_INT((int)rel15_ul->mcs_index),   //mcs
    T_INT((int)rel15_ul->mcs_table),  //mcs_table_index
    T_INT((int)rel15_ul->nrOfLayers), // num_layer 
    T_INT((int)rel15_ul->transform_precoding), // transformPrecoder_enabled = 0, transformPrecoder_disabled = 1
    T_INT((int)rel15_ul->dmrs_config_type), // dmrs_resource_map_config: pusch_dmrs_type1 = 0, pusch_dmrs_type2 = 1
    T_INT((int)rel15_ul->ul_dmrs_symb_pos), // used to derive the DMRS symbol positions
    T_INT((int)rdata->number_dmrs_symbols),
      //dmrs_start_ofdm_symbol
      //dmrs_duration_num_ofdm_symbols
      //dmrs_num_add_positions
    T_INT((int)dmrs_port), //dmrs_antenna_port
    T_INT((int)rel15_ul->scid), //dmrs_nscid
    T_INT((int)frame_parms->nb_antennas_rx), // rx antenna
    T_INT(0), //number_of_bits
    T_BUFFER((c16_t*)(&(rdata->rxFext_slot_mem[0])), rel15_ul->rb_size * NR_NB_SC_PER_RB * numSymbols * 4));

  // For testing purposes
  char *z = "yo";
  T(T_GNB_PHY_UL_FD_PUSCH_IQ_TEST,
    T_INT(0),
    T_INT(1),
    T_INT(2),
    T_INT(3),
    T_INT(4),
    T_INT(5),
    T_INT(6),
    T_INT(7),
    T_INT(8),
    T_INT(9),
    T_INT(10),
    T_INT(11),
    T_INT(12),
    T_INT(13),
    T_INT(14),
    T_INT(15),
    T_INT(16),
    T_INT(17),
    T_BUFFER(z, 3));
  T(T_GNB_PHY_UL_FD_PUSCH_IQ_TEST2,
    T_INT(0),
    T_INT(1),
    T_INT(2),
    T_INT(3),
    T_INT(4),
    T_INT(5),
    T_INT(6),
    T_INT(7),
    T_INT(8),
    T_INT(9),
    T_INT(10),
    T_INT(11),
    T_INT(12),
    T_INT(13),
    T_INT(14),
    T_INT(15),
    T_INT(16),
    T_INT(17),
    T_INT(18),
    T_INT(19),
    T_INT(20),
    T_INT(21),
    T_INT(22),
    T_INT(23),
    T_INT(24),
    T_INT(25),
    T_INT(26),
    T_INT(27),
    T_INT(28),
    T_INT(29),
    T_INT(30),
    T_INT(31),
    T_INT(32),
    T_INT(33),
    T_BUFFER(z, 3));
    
// write DMRS slot grid to file
#ifdef DEBUG_RX_FD_SLOT_FP32_TO_FILE
  if(captureData) {
    strcpy(prefix_filename, "./support_lti_6g_sw/testbenches/oai_record_data/rx_fd_slot_");
    char* rx_fd_slot_fp32_file_name = get_file_name_slot_w_timestamp(filename, prefix_filename,
                                                           frame,
                                                           ulsch_id,
                                                           slot,
                                                           "FP32");
    write_float_real_data_to_file(&rx_fd_iq_data[0],
                           rel15_ul->rb_size * NR_NB_SC_PER_RB * numSymbols * 2,
                           rx_fd_slot_fp32_file_name);
  }
#endif

// write DMRS slot grid to file 
#ifdef DEPUG_PUSCH_DMRS_TO_FILE
  if(captureData) {
    strcpy(prefix_filename,"./support_lti_6g_sw/testbenches/oai_record_data/pusch_dmrs_");
    char* pusch_dmrs_slot_file_name = get_file_name_slot_w_timestamp(filename, prefix_filename,
                                                                frame,
                                                                ulsch_id,
                                                                slot,
                                                                "INT16");
    write_c16_data_to_file((c16_t*)(&(rdata->pusch_dmrs_slot_mem[0])),
                               rel15_ul->rb_size * NR_NB_SC_PER_RB * numSymbols,
                               pusch_dmrs_slot_file_name);
  }
#endif

// Log GNB_PHY_UL_FD_DMRS using T-Tracer if activated
// FORMAT = int,frame : int,slot : int,datetime_yyyymmdd : int,datetime_hhmmssmmm : 
// int,frame_type : int,freq_range : int,subcarrier_spacing : int,cyclic_prefix : int,symbols_per_slot : 
// int,Nid_cell : int,rnti : 
// int,rb_size : int,rb_start : int,start_symbol_index : int,nr_of_symbols : 
// int,qam_mod_order : int,mcs_index : int,mcs_table : int,nrOfLayers : 
// int,transform_precoding : int,dmrs_config_type : int,ul_dmrs_symb_pos :  int,number_dmrs_symbols : int,dmrs_port : int,dmrs_nscid : 
// int,nb_antennas_rx : int,number_of_bits : buffer,data

  T(T_GNB_PHY_UL_FD_DMRS, 
    T_INT((int)frame), 
    T_INT((int)slot), 
    T_INT((int)split_time_stamp_and_convert_to_int(trace_time_stamp_neural_str,0, 8)), 
    T_INT((int)split_time_stamp_and_convert_to_int(trace_time_stamp_neural_str,8, 9)), 
    T_INT((int)frame_parms->frame_type), // Frame type (0 FDD, 1 TDD)  frame_structure
    T_INT((int)frame_parms->freq_range), // Frequency range (0 FR1, 1 FR2)
    T_INT((int)rel15_ul->subcarrier_spacing), // Subcarrier spacing (0 15kHz, 1 30kHz, 2 60kHz)
    T_INT((int)rel15_ul->cyclic_prefix), // Normal or extended prefix (0 normal, 1 extended)
    T_INT((int)frame_parms->symbols_per_slot), // Number of symbols per slot
    T_INT((int)frame_parms->Nid_cell),
    T_INT((int)rel15_ul->rnti),
    T_INT((int)rel15_ul->rb_size), 
    T_INT((int)rel15_ul->rb_start),
    T_INT((int)rel15_ul->start_symbol_index), //start_ofdm_symbol
    T_INT((int)rel15_ul->nr_of_symbols),  //num_ofdm_symbols
    T_INT((int)rel15_ul->qam_mod_order),  //modulation
    T_INT((int)rel15_ul->mcs_index),   //mcs
    T_INT((int)rel15_ul->mcs_table),  //mcs_table_index
    T_INT((int)rel15_ul->nrOfLayers), // num_layer 
    T_INT((int)rel15_ul->transform_precoding), // transformPrecoder_enabled = 0, transformPrecoder_disabled = 1
    T_INT((int)rel15_ul->dmrs_config_type), // dmrs_resource_map_config: pusch_dmrs_type1 = 0, pusch_dmrs_type2 = 1
    T_INT((int)rel15_ul->ul_dmrs_symb_pos), // used to derive the DMRS symbol positions
    T_INT((int)rdata->number_dmrs_symbols),
      //dmrs_start_ofdm_symbol
      //dmrs_duration_num_ofdm_symbols
      //dmrs_num_add_positions
    T_INT((int)dmrs_port), //dmrs_antenna_port
    T_INT((int)rel15_ul->scid), //dmrs_nscid
    T_INT((int)frame_parms->nb_antennas_rx), // rx antenna
    T_INT(0), //number_of_bits
    T_BUFFER((c16_t*)(&(rdata->pusch_dmrs_slot_mem[0])), rel15_ul->rb_size * NR_NB_SC_PER_RB * numSymbols * 4));

// write channel estimate slot grid to file 
#ifdef DEPUG_PUSCH_CH_EST_SLOT_INT16_TO_FILE
  if(captureData) {
    strcpy(prefix_filename,"./support_lti_6g_sw/testbenches/oai_record_data/pusch_ch_est_");
    char* pusch_ch_est_slot_file_name = get_file_name_slot_w_timestamp(filename, prefix_filename,
                                                                  frame,
                                                                  ulsch_id,
                                                                  slot,
                                                                  "INT16");
    write_c16_data_to_file((c16_t*)(&(rdata->pusch_ch_est_dmrs_pos_slot_mem[0])),
                               rel15_ul->rb_size * NR_NB_SC_PER_RB * numSymbols,
                               pusch_ch_est_slot_file_name);
    }
#endif

// Log GNB_PHY_UL_FD_CHAN_EST_DMRS_POS using T-Tracer if activated
// FORMAT = int,frame : int,slot : int,datetime_yyyymmdd : int,datetime_hhmmssmmm : 
// int,frame_type : int,freq_range : int,subcarrier_spacing : int,cyclic_prefix : int,symbols_per_slot : 
// int,Nid_cell : int,rnti : 
// int,rb_size : int,rb_start : int,start_symbol_index : int,nr_of_symbols : 
// int,qam_mod_order : int,mcs_index : int,mcs_table : int,nrOfLayers : 
// int,transform_precoding : int,dmrs_config_type : int,ul_dmrs_symb_pos :  int,number_dmrs_symbols : int,dmrs_port : int,dmrs_nscid : 
// int,nb_antennas_rx : int,number_of_bits : buffer,data

  T(T_GNB_PHY_UL_FD_CHAN_EST_DMRS_POS, 
    T_INT((int)frame), 
    T_INT((int)slot), 
    T_INT((int)split_time_stamp_and_convert_to_int(trace_time_stamp_neural_str,0, 8)), 
    T_INT((int)split_time_stamp_and_convert_to_int(trace_time_stamp_neural_str,8, 9)), 
    T_INT((int)frame_parms->frame_type), // Frame type (0 FDD, 1 TDD)  frame_structure
    T_INT((int)frame_parms->freq_range), // Frequency range (0 FR1, 1 FR2)
    T_INT((int)rel15_ul->subcarrier_spacing), // Subcarrier spacing (0 15kHz, 1 30kHz, 2 60kHz)
    T_INT((int)rel15_ul->cyclic_prefix), // Normal or extended prefix (0 normal, 1 extended)
    T_INT((int)frame_parms->symbols_per_slot), // Number of symbols per slot
    T_INT((int)frame_parms->Nid_cell),
    T_INT((int)rel15_ul->rnti),
    T_INT((int)rel15_ul->rb_size), 
    T_INT((int)rel15_ul->rb_start),
    T_INT((int)rel15_ul->start_symbol_index), //start_ofdm_symbol
    T_INT((int)rel15_ul->nr_of_symbols),  //num_ofdm_symbols
    T_INT((int)rel15_ul->qam_mod_order),  //modulation
    T_INT((int)rel15_ul->mcs_index),   //mcs
    T_INT((int)rel15_ul->mcs_table),  //mcs_table_index
    T_INT((int)rel15_ul->nrOfLayers), // num_layer 
    T_INT((int)rel15_ul->transform_precoding), // transformPrecoder_enabled = 0, transformPrecoder_disabled = 1
    T_INT((int)rel15_ul->dmrs_config_type), // dmrs_resource_map_config: pusch_dmrs_type1 = 0, pusch_dmrs_type2 = 1
    T_INT((int)rel15_ul->ul_dmrs_symb_pos), // used to derive the DMRS symbol positions
    T_INT((int)rdata->number_dmrs_symbols),
      //dmrs_start_ofdm_symbol
      //dmrs_duration_num_ofdm_symbols
      //dmrs_num_add_positions
    T_INT((int)dmrs_port), //dmrs_antenna_port
    T_INT((int)rel15_ul->scid), //dmrs_nscid
    T_INT((int)frame_parms->nb_antennas_rx), // rx antenna
    T_INT(0), //number_of_bits
    T_BUFFER((c16_t*)(&(rdata->pusch_ch_est_dmrs_pos_slot_mem[0])), rel15_ul->rb_size * NR_NB_SC_PER_RB * numSymbols * 4));

#if defined(DEPUG_PUSCH_CH_EST_FP32_TO_FILE)
  if(captureData) {
    strcpy(prefix_filename,"./support_lti_6g_sw/testbenches/oai_record_data/pusch_ch_est_");
    char* pusch_ch_est_slot_fp32_file_name = get_file_name_slot_w_timestamp(filename, prefix_filename,
                                                            frame,
                                                            ulsch_id,
                                                            slot,
                                                            "FP32");
    write_float_real_data_to_file(&(channel_est_iq_data[0]),
                           rel15_ul->rb_size * NR_NB_SC_PER_RB * numSymbols * 2,
                           pusch_ch_est_slot_fp32_file_name);
  }
#endif

  // measure the time of inference
  if(enable_print_elapsed_time_per_operation) 
    mem_init_start_time = get_nanos();
  
  RunInference(rx_fd_iq_data,
               tx_pilot_iq_data,
               channel_est_iq_data,
               &outputData,
               &out_size,
               0);

  if(enable_print_elapsed_time_per_operation) {
    mem_init_end_time = get_nanos();
    printf("Inference took %ld us \n", (mem_init_end_time- mem_init_start_time)/1000);}

#ifdef DEBUG_LLRs_SLOT_NEURAL_RX_TO_FILE
  if (captureData){
    strcpy(prefix_filename,"./support_lti_6g_sw/testbenches/oai_record_data/llrs_ai_all_");
    char* llrs_ai_all_file_name = get_file_name_slot_w_timestamp(filename, prefix_filename, frame, ulsch_id, slot, "FP32");
    write_float_real_data_to_file(outputData, (numSymbols * rel15_ul->rb_size * NR_NB_SC_PER_RB* numLLRs_nueral_rx * rel15_ul->nrOfLayers), llrs_ai_all_file_name);
  }
#endif

  // Extract LLRs for PUSCH from deepRx LLRs output grid
  // measure the time of LLRs extraction + scaling
  if(enable_print_elapsed_time_per_operation) 
    mem_init_start_time = get_nanos();

  nr_ulsch_extract_llrs_per_slot(gNB,
          ulsch_id,
          slot,
          frame_parms,
          pusch_vars, 
          rel15_ul,
          outputData, 
          llrs_neural_pusch_slot_mem,
          numLLRs_nueral_rx, 
          llrs_neural_pusch_slot_debug_mem,
          llrs_scaling_factor);

  if(enable_print_elapsed_time_per_operation) {
    mem_init_end_time = get_nanos();
    printf("LLRs ext and scaling took %ld us \n", (mem_init_end_time- mem_init_start_time)/1000);}

#ifdef DEBUG_LLRs_EXT_SLOT_NEURAL_RX_TO_FILE
  if (captureData) {
    strcpy(prefix_filename, "./support_lti_6g_sw/testbenches/oai_record_data/llrs_ai_ext_");
    int nb_re_pusch_slot_i = 0;
    for (int idx = rdata->startSymbol; idx < rdata->startSymbol+rdata->numSymbols; idx++)
       {nb_re_pusch_slot_i += gNB->pusch_vars[ulsch_id].ul_valid_re_per_slot[idx];}
    char* llrs_ai_file_name = get_file_name_slot_w_timestamp(filename, prefix_filename, frame, ulsch_id, slot, "FP32");
    write_float_real_data_to_file((float*) llrs_neural_pusch_slot_debug_mem, (nb_re_pusch_slot_i * rel15_ul->qam_mod_order * rel15_ul->nrOfLayers), llrs_ai_file_name);
  }
#endif

  // copy Rx FD data to PUSCH_vars for softscope
  if (enable_gnb_trad_receiver != true) {
    copy_uncomp_rx_fd_to_pusch_rx_comp(pusch_vars, rdata->rxFext_slot_mem, nb_layer, nb_rx_ant, rdata->startSymbol, rdata->numSymbols, buffer_length);
  }

  // remaining traditional processing + UnScrambling
  for (int symbol = rdata->startSymbol; symbol < rdata->startSymbol+rdata->numSymbols; symbol++) {
    int dmrs_symbol_flag = (rel15_ul->ul_dmrs_symb_pos >> symbol) & 0x01;
    if (dmrs_symbol_flag == 1) 
    {
      if ((rel15_ul->ul_dmrs_symb_pos >> ((symbol + 1) % frame_parms->symbols_per_slot)) & 0x01)
        AssertFatal(1==0,"Double DMRS configuration is not yet supported\n");
      gNB->pusch_vars[ulsch_id].dmrs_symbol = symbol;
    }

    if (gNB->pusch_vars[ulsch_id].ul_valid_re_per_slot[symbol] == 0) 
      continue;
    int soffset = (slot&3)*frame_parms->symbols_per_slot*frame_parms->ofdm_symbol_size;

    if (enable_gnb_trad_receiver){ // Traditional Receiver
      inner_rx(gNB,
              ulsch_id,
              frame,
              slot,
              frame_parms,
              pusch_vars, 
              rel15_ul,
              gNB->common_vars.rxdataF, 
              (c16_t**)gNB->pusch_vars[ulsch_id].ul_ch_estimates, 
              rdata->llr_layers,
              soffset,
              gNB->pusch_vars[ulsch_id].ul_valid_re_per_slot[symbol],
              symbol, 
              gNB->pusch_vars[ulsch_id].log2_maxh,
              rdata->nvar,
              rxFext_slot,
              chFext_slot,
              rdata->startSymbol);
    }
//NI Modifications
#ifdef DEPUG_PUSCH_INNER_RX_CONFIG
    printf("ulsch_id %d, slot %d, symbol %d, nb_layer %d, nb_rx_ant %d, qam %d \n", ulsch_id, slot, symbol, nb_layer, nb_rx_ant, rel15_ul->qam_mod_order);
    printf("buffer_length %d, rb %d, dmrs_symbol_flag %d, soffset %d\n", buffer_length, rel15_ul->rb_size, dmrs_symbol_flag, soffset);
#endif

    int nb_re_pusch = gNB->pusch_vars[ulsch_id].ul_valid_re_per_slot[symbol];
    // --------------------------------------------------------------
    // layer de-mapping
    // --------------------------------------------------------------
    int16_t* llr_ptr = &rdata->llr_layers[0][pusch_vars->llr_offset[symbol]];
    // --------------------------------------------------------------
    // unscrambling
    // --------------------------------------------------------------
    int16_t *llr16 = (int16_t*)&rdata->llr[pusch_vars->llr_offset[symbol] * rel15_ul->nrOfLayers];
    int16_t *s = rdata->scramblingSequence + pusch_vars->llr_offset[symbol] * rel15_ul->nrOfLayers;
    const int end = nb_re_pusch * rel15_ul->qam_mod_order * rel15_ul->nrOfLayers;

    // Get Traditional RX LLRs
    if (enable_gnb_trad_receiver) {
      if (rel15_ul->nrOfLayers != 1) {
        llr_ptr = &rdata->llr[pusch_vars->llr_offset[symbol] * rel15_ul->nrOfLayers];
        for (int i = 0; i < (nb_re_pusch); i++) 
          for (int l = 0; l < rel15_ul->nrOfLayers; l++) 
            for (int m = 0; m < rel15_ul->qam_mod_order; m++) 
              llr_ptr[i*rel15_ul->nrOfLayers*rel15_ul->qam_mod_order+l*rel15_ul->qam_mod_order+m] = rdata->llr_layers[l][pusch_vars->llr_offset[symbol] + i*rel15_ul->qam_mod_order+m];
        }
      // unscrambling
      for (int i = 0; i < end; i++) {
        llr16[i] = llr_ptr[i] * s[i];}
    }
  
    // Write LLRs of given symbol to memory to be writen later to file  
#ifdef DEBUG_LLRs_SLOT_TRAD_RX_TO_FILE
    if (captureData)
      copy_int16_symbol_memory_to_slot_memory((int16_t*) llr_ptr,
                                              llrs_traditional_rx_slot_mem,
                                              pusch_vars->llr_offset[symbol],
                                              (nb_re_pusch * rel15_ul->qam_mod_order * rel15_ul->nrOfLayers));
#endif

#ifdef DEBUG_LLRs_UNSCRAMBLED_SLOT_TRAD_RX_TO_FILE
    if (captureData)
      copy_int16_symbol_memory_to_slot_memory((int16_t*) llr16,
                                              llrs_unscrambled_trad_rx_slot_mem,
                                              pusch_vars->llr_offset[symbol],
                                              (nb_re_pusch * rel15_ul->qam_mod_order * rel15_ul->nrOfLayers));
#endif

    // Get Neural RX LLRs
    if(enable_gnb_neural_llrs) {
        llr_ptr = &rdata->llr[pusch_vars->llr_offset[symbol] * rel15_ul->nrOfLayers];
        for (int i = 0; i < (nb_re_pusch); i++) 
          for (int l = 0; l < rel15_ul->nrOfLayers; l++) 
            for (int m = 0; m < rel15_ul->qam_mod_order; m++) 
              llr_ptr[i*rel15_ul->nrOfLayers*rel15_ul->qam_mod_order+l*rel15_ul->qam_mod_order+m] = llrs_neural_pusch_slot_mem[pusch_vars->llr_offset[symbol] + i*rel15_ul->qam_mod_order+m];
      // unscrambling
      for (int i = 0; i < end; i++) {
        llr16[i] = llr_ptr[i] * s[i];}
    }
#ifdef DEBUG_LLRs_UNSCRAMBLED_SLOT_NEURAL_RX_TO_FILE
    if (captureData)
      copy_int16_symbol_memory_to_slot_memory((int16_t*) llr16,
                                              llrs_unscrambled_neural_rx_slot_mem,
                                              pusch_vars->llr_offset[symbol],
                                              (nb_re_pusch * rel15_ul->qam_mod_order * rel15_ul->nrOfLayers));
#endif
  
  } // end of symbols

  // write extracted Rx FD data to files
  // assume rel15_ul->nrOfLayers =1, nb_rx_ant = 1
  int nb_re_pusch_slot = 0;
  for (int idx = rdata->startSymbol; idx < rdata->startSymbol+rdata->numSymbols; idx++)
    {nb_re_pusch_slot += gNB->pusch_vars[ulsch_id].ul_valid_re_per_slot[idx];}

#ifdef DEBUG_RX_FD_EXT_TRAD_SLOT_TO_FILE
  if (captureData){
    strcpy (prefix_filename, "./support_lti_6g_sw/testbenches/oai_record_data/rx_fd_slot_trad_");
    char* rx_fd_file_name = get_file_name_slot_w_timestamp(filename, prefix_filename, frame, ulsch_id, slot,"INT16");
    write_c16_data_to_file((c16_t*)rxFext_slot, nb_re_pusch_slot, rx_fd_file_name);
  }
#endif
  
  // write extracted channel estimates to files
  // assume rel15_ul->nrOfLayers =1, nb_rx_ant = 1
#ifdef DEPUG_PUSCH_CH_EST_TRAD_TO_FILE
  if(captureData) {
    strcpy (prefix_filename, "./support_lti_6g_sw/testbenches/oai_record_data/pusch_ch_est_trad_");
    char* ch_est_file_name = get_file_name_slot_w_timestamp(filename, prefix_filename, frame, ulsch_id, slot,"INT16");
    write_c16_data_to_file((c16_t*)chFext_slot,nb_re_pusch_slot, ch_est_file_name);
 }
#endif

// write LLRs to file  
#ifdef DEBUG_LLRs_SLOT_TRAD_RX_TO_FILE
  if (captureData) {
    strcpy (prefix_filename,"./support_lti_6g_sw/testbenches/oai_record_data/llrs_trad_");
    char* rx_file_name = get_file_name_slot_w_timestamp(filename, prefix_filename, frame, ulsch_id, slot, "INT16");
    write_int16_data_to_file((int16_t*) llrs_traditional_rx_slot_mem, (nb_re_pusch_slot* rel15_ul->qam_mod_order * rel15_ul->nrOfLayers), rx_file_name);
  }
#endif

// write unscrambled LLRs of Trad RX to file  
#ifdef DEBUG_LLRs_UNSCRAMBLED_SLOT_TRAD_RX_TO_FILE
  if (captureData) {
    strcpy (prefix_filename,"./support_lti_6g_sw/testbenches/oai_record_data/llrs_trad_unscrambled_");
    char* rx_file_name = get_file_name_slot_w_timestamp(filename, prefix_filename, frame, ulsch_id, slot, "INT16");
    write_int16_data_to_file((int16_t*) llrs_unscrambled_trad_rx_slot_mem, (nb_re_pusch_slot* rel15_ul->qam_mod_order * rel15_ul->nrOfLayers), rx_file_name);
  }
#endif

// write unscrambled LLRs of Neural RX to file  
#ifdef DEBUG_LLRs_UNSCRAMBLED_SLOT_NEURAL_RX_TO_FILE
  if (captureData) {
    strcpy (prefix_filename,"./support_lti_6g_sw/testbenches/oai_record_data/llrs_ai_unscrambled_");
    char* rx_file_name = get_file_name_slot_w_timestamp(filename, prefix_filename, frame, ulsch_id, slot, "INT16");
    write_int16_data_to_file((int16_t*) llrs_unscrambled_neural_rx_slot_mem, (nb_re_pusch_slot* rel15_ul->qam_mod_order * rel15_ul->nrOfLayers), rx_file_name);
  }
#endif

}

//----------------------------------------------------------
//------------------- Main PUSCH Demod Function ------------
//----------------------------------------------------------
int nr_neural_rx_pusch_tp(PHY_VARS_gNB *gNB,
                   uint8_t ulsch_id,
                   uint32_t frame,
                   uint8_t slot,
                   unsigned char harq_pid)
{
  uint8_t aarx;
  uint32_t bwp_start_subcarrier;

  NR_DL_FRAME_PARMS *frame_parms = &gNB->frame_parms;
  nfapi_nr_pusch_pdu_t *rel15_ul = &gNB->ulsch[ulsch_id].harq_process->ulsch_pdu;
  
  NR_gNB_PUSCH *pusch_vars = &gNB->pusch_vars[ulsch_id];
  pusch_vars->dmrs_symbol = INVALID_VALUE;
  int nbSymb = 0;
  bwp_start_subcarrier = ((rel15_ul->rb_start + rel15_ul->bwp_start)*NR_NB_SC_PER_RB + frame_parms->first_carrier_offset) % frame_parms->ofdm_symbol_size;
  LOG_D(PHY,"pusch %d.%d : bwp_start_subcarrier %d, rb_start %d, first_carrier_offset %d\n", frame,slot,bwp_start_subcarrier, rel15_ul->rb_start, frame_parms->first_carrier_offset);
  LOG_D(PHY,"pusch %d.%d : ul_dmrs_symb_pos %x\n",frame,slot,rel15_ul->ul_dmrs_symb_pos);

 
  int buffer_length = (rel15_ul->rb_size * NR_NB_SC_PER_RB + 15) & ~15; // Although every DMRS symbol has REs equal to half of OFDM Symbol
  int buffer_length_slot = buffer_length * 14 ; // 14 OFDM Symbols per slot 
  int nb_rx_ant = frame_parms->nb_antennas_rx;
  int nb_layer = rel15_ul->nrOfLayers;

  // Initialize memory for DMRS signal
  c16_t pusch_dmrs_slot_mem[nb_layer * buffer_length_slot] __attribute__((aligned(32)));
  memset(pusch_dmrs_slot_mem, 0, sizeof(c16_t) * nb_layer * buffer_length_slot);

  // Initialize memory for channel estimates
  c16_t pusch_ch_est_dmrs_pos_slot_mem[buffer_length_slot * nb_layer * nb_rx_ant] __attribute__((aligned(32)));
  memset(pusch_ch_est_dmrs_pos_slot_mem, 0, sizeof(c16_t) * buffer_length_slot * nb_layer * nb_rx_ant );

  // memory to store extracted data including PUSCH + DMRS
  c16_t rxFext_slot_mem[nb_rx_ant*buffer_length_slot] __attribute__((aligned(32)));
  memset(rxFext_slot_mem, 0, sizeof(c16_t) * nb_rx_ant*buffer_length_slot);

  //----------------------------------------------------------
  //------------------- Channel estimation -------------------
  //----------------------------------------------------------
  start_meas(&gNB->ulsch_channel_estimation_stats);
  int max_ch = 0;
  uint32_t nvar = 0;
  for(uint8_t symbol = rel15_ul->start_symbol_index; symbol < (rel15_ul->start_symbol_index + rel15_ul->nr_of_symbols); symbol++) {
    uint8_t dmrs_symbol_flag = (rel15_ul->ul_dmrs_symb_pos >> symbol) & 0x01;
    LOG_D(PHY, "symbol %d, dmrs_symbol_flag :%d\n", symbol, dmrs_symbol_flag);
// NI Modifications
#ifdef DEPUG_PUSCH_DMRS
      char time_stamp_str[30];
      printf("%s ", get_time_stamp_usec(time_stamp_str));
      printf("pusch_pdu->scid %d, pusch_pdu->ul_dmrs_scrambling_id %d, dmrs_ports %d dmrs_ports layer0 %d ", rel15_ul->scid, rel15_ul->ul_dmrs_scrambling_id, rel15_ul->dmrs_ports, get_dmrs_port(0,rel15_ul->dmrs_ports));
      printf("slot %d, numsymbols %d, symbol %d, ul_dmrs_symb_pos %d, dmrs_symbol_flag %d\n",  slot, rel15_ul->nr_of_symbols, symbol, rel15_ul->ul_dmrs_symb_pos, dmrs_symbol_flag);
#endif
    
    if (dmrs_symbol_flag == 1) {
      if (pusch_vars->dmrs_symbol == INVALID_VALUE)
        pusch_vars->dmrs_symbol = symbol;

      for (int nl=0; nl<rel15_ul->nrOfLayers; nl++) {
        uint32_t nvar_tmp = 0;
        nr_pusch_channel_estimation_neural_rx(gNB,
                                    slot,
                                    nl,
                                    get_dmrs_port(nl,rel15_ul->dmrs_ports),
                                    symbol,
                                    ulsch_id,
                                    bwp_start_subcarrier,
                                    rel15_ul,
                                    &max_ch,
                                    &nvar_tmp, 
                                    nl, 
                                    pusch_dmrs_slot_mem,
                                    pusch_ch_est_dmrs_pos_slot_mem);
        nvar += nvar_tmp;
      }

      // measure the SNR from the channel estimation
      nr_gnb_measurements(gNB, 
                          &gNB->ulsch[ulsch_id], 
                          pusch_vars, 
                          symbol, 
                          rel15_ul->nrOfLayers, 
                          frame);
      allocCast2D(n0_subband_power,
                  unsigned int,
                  gNB->measurements.n0_subband_power,
                  frame_parms->nb_antennas_rx,
                  frame_parms->N_RB_UL,
                  false);
      for (aarx = 0; aarx < frame_parms->nb_antennas_rx; aarx++) 
      {
        if (symbol == rel15_ul->start_symbol_index) 
        {
          pusch_vars->ulsch_power[aarx] = 0;
          pusch_vars->ulsch_noise_power[aarx] = 0;
        }
        for (int aatx = 0; aatx < rel15_ul->nrOfLayers; aatx++) {
          pusch_vars->ulsch_power[aarx] += signal_energy_nodc(
              &pusch_vars->ul_ch_estimates[aatx * gNB->frame_parms.nb_antennas_rx + aarx][symbol * frame_parms->ofdm_symbol_size],
              rel15_ul->rb_size * 12);
        }
        for (int rb = 0; rb < rel15_ul->rb_size; rb++)
          pusch_vars->ulsch_noise_power[aarx] += 
            n0_subband_power[aarx][rel15_ul->bwp_start + rel15_ul->rb_start + rb] / rel15_ul->rb_size;
      }
    }
  }

  nvar /= (rel15_ul->nr_of_symbols * rel15_ul->nrOfLayers * frame_parms->nb_antennas_rx);

  // averaging time domain channel estimates
  if (gNB->chest_time == 1) 
  {
    if (enable_gnb_trad_receiver){
    nr_chest_time_domain_avg(frame_parms,
                             pusch_vars->ul_ch_estimates,
                             rel15_ul->nr_of_symbols,
                             rel15_ul->start_symbol_index,
                             rel15_ul->ul_dmrs_symb_pos,
                             rel15_ul->rb_size);
    }
    pusch_vars->dmrs_symbol = get_next_dmrs_symbol_in_slot(rel15_ul->ul_dmrs_symb_pos, 
                                                           rel15_ul->start_symbol_index, 
                                                           rel15_ul->nr_of_symbols);
  }

  stop_meas(&gNB->ulsch_channel_estimation_stats);

  start_meas(&gNB->rx_pusch_init_stats);

  // calculate the number of dmrs symbols in the slot
  int number_dmrs_symbols = 0;
  for (int l = rel15_ul->start_symbol_index; l < rel15_ul->start_symbol_index + rel15_ul->nr_of_symbols; l++)
    number_dmrs_symbols += ((rel15_ul->ul_dmrs_symb_pos)>>l) & 0x01;


  // Scrambling initialization
  int nb_re_dmrs;
  if (rel15_ul->dmrs_config_type == pusch_dmrs_type1)
    nb_re_dmrs = 6*rel15_ul->num_dmrs_cdm_grps_no_data;
  else
    nb_re_dmrs = 4*rel15_ul->num_dmrs_cdm_grps_no_data;

  uint32_t unav_res = 0;
  if (rel15_ul->pdu_bit_map & PUSCH_PDU_BITMAP_PUSCH_PTRS) {
    uint16_t ptrsSymbPos = 0;
    set_ptrs_symb_idx(&ptrsSymbPos,
                      rel15_ul->nr_of_symbols,
                      rel15_ul->start_symbol_index,
                      1 << rel15_ul->pusch_ptrs.ptrs_time_density,
                      rel15_ul->ul_dmrs_symb_pos);
    int ptrsSymbPerSlot = get_ptrs_symbols_in_slot(ptrsSymbPos, rel15_ul->start_symbol_index, rel15_ul->nr_of_symbols);
    int n_ptrs = (rel15_ul->rb_size + rel15_ul->pusch_ptrs.ptrs_freq_density - 1) / rel15_ul->pusch_ptrs.ptrs_freq_density;
    unav_res = n_ptrs * ptrsSymbPerSlot;
  }

  // get how many bit in a slot //
  int G = nr_get_G(rel15_ul->rb_size,
                   rel15_ul->nr_of_symbols,
                   nb_re_dmrs,
                   number_dmrs_symbols, // number of dmrs symbols irrespective of single or double symbol dmrs
                   unav_res,
                   rel15_ul->qam_mod_order,
                   rel15_ul->nrOfLayers);
  gNB->ulsch[ulsch_id].unav_res = unav_res;
  
  //NI Modifications 
  #ifdef DEPUG_PUSCH_DMRS
  // get how many bit in a slot //
  printf("rel15_ul->rb_size %d,rel15_ul->nr_of_symbols %d, nb_re_dmrs %d, number_dmrs_symbols %d, rel15_ul->qam_mod_order %d, rel15_ul->nrOfLayers %d, rel15_ul->num_dmrs_cdm_grps_no_data %d, G %d \n", rel15_ul->rb_size,
                   rel15_ul->nr_of_symbols,
                   nb_re_dmrs,
                   number_dmrs_symbols, // number of dmrs symbols irrespective of single or double symbol dmrs
                   rel15_ul->qam_mod_order,
                   rel15_ul->nrOfLayers, rel15_ul->num_dmrs_cdm_grps_no_data, G);
  #endif

  // initialize scrambling sequence //
  int16_t scramblingSequence[G + 96] __attribute__((aligned(32)));

  nr_codeword_unscrambling_init(scramblingSequence, G, 0, rel15_ul->data_scrambling_id, rel15_ul->rnti);

  // first the computation of channel levels

  int nb_re_pusch = 0, meas_symbol = -1;
  for(meas_symbol = rel15_ul->start_symbol_index; 
      meas_symbol < (rel15_ul->start_symbol_index + rel15_ul->nr_of_symbols); 
      meas_symbol++) 
    if ((nb_re_pusch = get_nb_re_pusch(frame_parms,rel15_ul,meas_symbol)) > 0)
      break;

  AssertFatal(nb_re_pusch>0 && meas_symbol>=0,"nb_re_pusch %d cannot be 0 or meas_symbol %d cannot be negative here\n",nb_re_pusch,meas_symbol);

  // extract the first dmrs for the channel level computation
  // extract the data in the OFDM frame, to the start of the array
  int soffset = (slot&3)*frame_parms->symbols_per_slot*frame_parms->ofdm_symbol_size;

  nb_re_pusch = (nb_re_pusch + 15) & ~15;

  for (int aarx = 0; aarx < frame_parms->nb_antennas_rx; aarx++) 
    for (int aatx = 0; aatx < rel15_ul->nrOfLayers; aatx++) 
      nr_ulsch_extract_rbs(gNB->common_vars.rxdataF[aarx],
                            (c16_t *)pusch_vars->ul_ch_estimates[aatx * frame_parms->nb_antennas_rx + aarx],
                            (c16_t*)&pusch_vars->rxdataF_ext[aarx][meas_symbol * nb_re_pusch],
                            (c16_t*)&pusch_vars->ul_ch_estimates_ext[aatx*frame_parms->nb_antennas_rx+aarx][meas_symbol * nb_re_pusch],
                            soffset + meas_symbol * frame_parms->ofdm_symbol_size,
                            pusch_vars->dmrs_symbol * frame_parms->ofdm_symbol_size,
                            aarx,
                            (rel15_ul->ul_dmrs_symb_pos >> meas_symbol) & 0x01, 
                            rel15_ul,
                            frame_parms);

  int avgs = 0;
  int avg[frame_parms->nb_antennas_rx*rel15_ul->nrOfLayers];
  uint8_t shift_ch_ext = rel15_ul->nrOfLayers > 1 ? log2_approx(max_ch >> 11) : 0;

  //----------------------------------------------------------
  //--------------------- Channel Scaling --------------------
  //----------------------------------------------------------
  if (enable_gnb_trad_receiver)
  {
    nr_ulsch_scale_channel(pusch_vars->ul_ch_estimates_ext,
                          frame_parms,
                          meas_symbol,
                          (rel15_ul->ul_dmrs_symb_pos >> meas_symbol) & 0x01,
                          nb_re_pusch,
                          rel15_ul->nrOfLayers,
                          rel15_ul->rb_size,
                          shift_ch_ext);
    
    nr_ulsch_channel_level(pusch_vars->ul_ch_estimates_ext,
                          frame_parms,
                          avg,
                          meas_symbol, // index of the start symbol
                          nb_re_pusch, // number of the re in pusch
                          rel15_ul->nrOfLayers);

    for (int aatx = 0; aatx < rel15_ul->nrOfLayers; aatx++)
      for (int aarx = 0; aarx < frame_parms->nb_antennas_rx; aarx++)
        avgs = cmax(avgs, avg[aatx*frame_parms->nb_antennas_rx+aarx]);
    
    pusch_vars->log2_maxh = (log2_approx(avgs) >> 1);

    if (rel15_ul->nrOfLayers == 2 && rel15_ul->qam_mod_order >= 6)
      pusch_vars->log2_maxh = (log2_approx(avgs) >> 1) - 3; // for MMSE
    else if (rel15_ul->nrOfLayers == 1)
      pusch_vars->log2_maxh = (log2_approx(avgs) >> 1) + 1 + log2_approx(frame_parms->nb_antennas_rx >> 2);
    
    if (pusch_vars->log2_maxh < 0)
      pusch_vars->log2_maxh = 0;
  }

  stop_meas(&gNB->rx_pusch_init_stats);

  start_meas(&gNB->rx_pusch_symbol_processing_stats);

  int numSymbols = gNB->num_pusch_symbols_per_thread;
  // NI Modifications - since we are running the neural receiver on a slot level
  numSymbols = rel15_ul->nr_of_symbols;

  // here start slot processing after channel estimation:
  // nr_pusch_slot_neural_processing(rdata);

  for(uint8_t symbol = rel15_ul->start_symbol_index; 
      symbol < (rel15_ul->start_symbol_index + rel15_ul->nr_of_symbols); 
      symbol += numSymbols) 
  { 
    int total_res = 0;
    for (int s = 0; s < numSymbols;s++) { 
      pusch_vars->ul_valid_re_per_slot[symbol+s] = get_nb_re_pusch(frame_parms,rel15_ul,symbol+s);
      pusch_vars->llr_offset[symbol+s] = ((symbol+s) == rel15_ul->start_symbol_index) ? 
                                         0 : 
                                         pusch_vars->llr_offset[symbol+s-1] + pusch_vars->ul_valid_re_per_slot[symbol+s-1] * rel15_ul->qam_mod_order;
      total_res+=pusch_vars->ul_valid_re_per_slot[symbol+s];
    }
    if (total_res > 0) {
      union puschSymbolReqUnion id = {.s={ulsch_id,frame,slot,0}};
      id.p=1+symbol;
      notifiedFIFO_elt_t *req = newNotifiedFIFO_elt(sizeof(puschSymbolProc_t), id.p, &gNB->respPuschSymb, &nr_pusch_slot_neural_processing); // create a job for Tpool
      puschSymbolProc_t *rdata = (puschSymbolProc_t*)NotifiedFifoData(req); // data for the job

      rdata->gNB = gNB;
      rdata->frame_parms = frame_parms;
      rdata->rel15_ul = rel15_ul;
      //NI Modifications
      rdata->frame = frame;
      rdata->slot = slot;
      rdata->startSymbol = symbol;
      rdata->numSymbols = numSymbols;
      rdata->ulsch_id = ulsch_id;
      rdata->llr = pusch_vars->llr;
      rdata->llr_layers = pusch_vars->llr_layers;
      rdata->scramblingSequence = scramblingSequence;
      rdata->nvar = nvar;
      //NI Modifications
      rdata->pusch_dmrs_slot_mem = pusch_dmrs_slot_mem;
      rdata->pusch_ch_est_dmrs_pos_slot_mem = pusch_ch_est_dmrs_pos_slot_mem;
      rdata->rxFext_slot_mem = rxFext_slot_mem;
      rdata->number_dmrs_symbols = number_dmrs_symbols;

      if (rel15_ul->pdu_bit_map & PUSCH_PDU_BITMAP_PUSCH_PTRS) {
        nr_pusch_slot_neural_processing(rdata);
      } else {
        pushTpool(&gNB->threadPool, req);
        nbSymb++;
      }

      LOG_D(PHY,"%d.%d Added symbol %d (count %d) to process, in pipe\n",frame,slot,symbol,nbSymb);
    }
  } // symbol loop

  while (nbSymb > 0) {
    notifiedFIFO_elt_t *req = pullTpool(&gNB->respPuschSymb, &gNB->threadPool);
    nbSymb--;
    delNotifiedFIFO_elt(req);
  }

  stop_meas(&gNB->rx_pusch_symbol_processing_stats);
  return 0;
}
