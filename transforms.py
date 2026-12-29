# PyTorch
import torch
# Ready-made functions
from torch.nn import functional as F

# NumPy
import numpy as np


# Smallest allowed width of a curve piece
DEFAULT_MIN_BIN_WIDTH = 1e-3
# Smallest allowed height
DEFAULT_MIN_BIN_HEIGHT = 1e-3
# Smallest allowed slope
DEFAULT_MIN_DERIVATIVE = 1e-3


# A CURVE made of small pieces; it can be run forward and exactly backward
def piecewise_rational_quadratic_transform(inputs, 
                                           unnormalized_widths,
                                           unnormalized_heights,
                                           unnormalized_derivatives,
                                           inverse=False,
                                           tails=None, 
                                           tail_bound=1.,
                                           min_bin_width=DEFAULT_MIN_BIN_WIDTH,
                                           min_bin_height=DEFAULT_MIN_BIN_HEIGHT,
                                           min_derivative=DEFAULT_MIN_DERIVATIVE):

    # Without straight ends
    if tails is None:
        # Use the plain curve
        spline_fn = rational_quadratic_spline
        # No extra settings
        spline_kwargs = {}
    # With straight ends
    else:
        # Use the version for any input
        spline_fn = unconstrained_rational_quadratic_spline
        # Extra settings
        spline_kwargs = {
            # Kind of ends
            'tails': tails,
            # Where the curve stops
            'tail_bound': tail_bound
        }

    # Run the chosen function
    outputs, logabsdet = spline_fn(
            inputs=inputs,
            unnormalized_widths=unnormalized_widths,
            unnormalized_heights=unnormalized_heights,
            unnormalized_derivatives=unnormalized_derivatives,
            inverse=inverse,
            min_bin_width=min_bin_width,
            min_bin_height=min_bin_height,
            min_derivative=min_derivative,
            **spline_kwargs
    )
    # Give results
    return outputs, logabsdet


# Finds which piece each input belongs to
def searchsorted(bin_locations, inputs, eps=1e-6):
    # Include the last edge
    bin_locations[..., -1] += eps
    # Count how many edges are below the input
    return torch.sum(
        inputs[..., None] >= bin_locations,
        dim=-1
    ) - 1


# Curve inside the range, straight line outside
def unconstrained_rational_quadratic_spline(inputs,
                                            unnormalized_widths,
                                            unnormalized_heights,
                                            unnormalized_derivatives,
                                            inverse=False,
                                            tails='linear',
                                            tail_bound=1.,
                                            min_bin_width=DEFAULT_MIN_BIN_WIDTH,
                                            min_bin_height=DEFAULT_MIN_BIN_HEIGHT,
                                            min_derivative=DEFAULT_MIN_DERIVATIVE):
    # Inputs inside the range
    inside_interval_mask = (inputs >= -tail_bound) & (inputs <= tail_bound)
    # Inputs outside
    outside_interval_mask = ~inside_interval_mask

    # Empty outputs
    outputs = torch.zeros_like(inputs)
    # Empty stretch values
    logabsdet = torch.zeros_like(inputs)

    # Straight ends
    if tails == 'linear':
        # Add slopes for both ends
        unnormalized_derivatives = F.pad(unnormalized_derivatives, pad=(1, 1))
        # Value that gives slope 1
        constant = np.log(np.exp(1 - min_derivative) - 1)
        # Left end
        unnormalized_derivatives[..., 0] = constant
        # Right end
        unnormalized_derivatives[..., -1] = constant

        # Outside: keep the input unchanged
        outputs[outside_interval_mask] = inputs[outside_interval_mask]
        # No stretching there
        logabsdet[outside_interval_mask] = 0
    # Other kinds
    else:
        # Not supported
        raise RuntimeError('{} tails are not implemented.'.format(tails))

    # Inside: use the curve
    outputs[inside_interval_mask], logabsdet[inside_interval_mask] = rational_quadratic_spline(
        inputs=inputs[inside_interval_mask],
        unnormalized_widths=unnormalized_widths[inside_interval_mask, :],
        unnormalized_heights=unnormalized_heights[inside_interval_mask, :],
        unnormalized_derivatives=unnormalized_derivatives[inside_interval_mask, :],
        inverse=inverse,
        left=-tail_bound, right=tail_bound, bottom=-tail_bound, top=tail_bound,
        min_bin_width=min_bin_width,
        min_bin_height=min_bin_height,
        min_derivative=min_derivative
    )

    # Give results
    return outputs, logabsdet

# The curve itself
def rational_quadratic_spline(inputs,
                              unnormalized_widths,
                              unnormalized_heights,
                              unnormalized_derivatives,
                              inverse=False,
                              left=0., right=1., bottom=0., top=1.,
                              min_bin_width=DEFAULT_MIN_BIN_WIDTH,
                              min_bin_height=DEFAULT_MIN_BIN_HEIGHT,
                              min_derivative=DEFAULT_MIN_DERIVATIVE):
    # Check the input range
    if torch.min(inputs) < left or torch.max(inputs) > right:
        # Stop if outside
        raise ValueError('Input to a transform is not within its domain')

    # Number of pieces
    num_bins = unnormalized_widths.shape[-1]

    # Check the smallest width
    if min_bin_width * num_bins > 1.0:
        # Stop
        raise ValueError('Minimal bin width too large for the number of bins')
    # Check the smallest height
    if min_bin_height * num_bins > 1.0:
        # Stop
        raise ValueError('Minimal bin height too large for the number of bins')

    # Widths that add to 1
    widths = F.softmax(unnormalized_widths, dim=-1)
    # Not too small
    widths = min_bin_width + (1 - min_bin_width * num_bins) * widths
    # Running total: the edges
    cumwidths = torch.cumsum(widths, dim=-1)
    # Add the start edge
    cumwidths = F.pad(cumwidths, pad=(1, 0), mode='constant', value=0.0)
    # Stretch to the range
    cumwidths = (right - left) * cumwidths + left
    # Fix the first edge
    cumwidths[..., 0] = left
    # Fix the last edge
    cumwidths[..., -1] = right
    # Final widths
    widths = cumwidths[..., 1:] - cumwidths[..., :-1]

    # Positive slopes
    derivatives = min_derivative + F.softplus(unnormalized_derivatives)

    # Heights that add to 1
    heights = F.softmax(unnormalized_heights, dim=-1)
    # Not too small
    heights = min_bin_height + (1 - min_bin_height * num_bins) * heights
    # Running total
    cumheights = torch.cumsum(heights, dim=-1)
    # Add the start
    cumheights = F.pad(cumheights, pad=(1, 0), mode='constant', value=0.0)
    # Stretch to the range
    cumheights = (top - bottom) * cumheights + bottom
    # Fix first
    cumheights[..., 0] = bottom
    # Fix last
    cumheights[..., -1] = top
    # Final heights
    heights = cumheights[..., 1:] - cumheights[..., :-1]

    # Backward
    if inverse:
        # Find the piece by height
        bin_idx = searchsorted(cumheights, inputs)[..., None]
    # Forward
    else:
        # Find the piece by width
        bin_idx = searchsorted(cumwidths, inputs)[..., None]

    # Start of the piece (x)
    input_cumwidths = cumwidths.gather(-1, bin_idx)[..., 0]
    # Width of the piece
    input_bin_widths = widths.gather(-1, bin_idx)[..., 0]

    # Start of the piece (y)
    input_cumheights = cumheights.gather(-1, bin_idx)[..., 0]
    # Average slope of each piece
    delta = heights / widths
    # Slope of this piece
    input_delta = delta.gather(-1, bin_idx)[..., 0]

    # Slope at its start
    input_derivatives = derivatives.gather(-1, bin_idx)[..., 0]
    # Slope at its end
    input_derivatives_plus_one = derivatives[..., 1:].gather(-1, bin_idx)[..., 0]

    # Height of the piece
    input_heights = heights.gather(-1, bin_idx)[..., 0]

    # Backward: solve a square equation
    if inverse:
        # First number
        a = (((inputs - input_cumheights) * (input_derivatives
                                             + input_derivatives_plus_one
                                             - 2 * input_delta)
              + input_heights * (input_delta - input_derivatives)))
        # Second number
        b = (input_heights * input_derivatives
             - (inputs - input_cumheights) * (input_derivatives
                                              + input_derivatives_plus_one
                                              - 2 * input_delta))
        # Third number
        c = - input_delta * (inputs - input_cumheights)

        # Part under the square root
        discriminant = b.pow(2) - 4 * a * c
        # It must not be negative
        assert (discriminant >= 0).all()

        # Solution between 0 and 1
        root = (2 * c) / (-b - torch.sqrt(discriminant))
        # Back to the original value
        outputs = root * input_bin_widths + input_cumwidths

        # Helper value
        theta_one_minus_theta = root * (1 - root)
        # Bottom part of the slope formula
        denominator = input_delta + ((input_derivatives + input_derivatives_plus_one - 2 * input_delta)
                                     * theta_one_minus_theta)
        # Top part
        derivative_numerator = input_delta.pow(2) * (input_derivatives_plus_one * root.pow(2)
                                                     + 2 * input_delta * theta_one_minus_theta
                                                     + input_derivatives * (1 - root).pow(2))
        # How much it stretched
        logabsdet = torch.log(derivative_numerator) - 2 * torch.log(denominator)

        # Backward stretch is the opposite sign
        return outputs, -logabsdet
    # Forward
    else:
        # Position inside the piece, 0 to 1
        theta = (inputs - input_cumwidths) / input_bin_widths
        # Helper value
        theta_one_minus_theta = theta * (1 - theta)

        # Top of the curve formula
        numerator = input_heights * (input_delta * theta.pow(2)
                                     + input_derivatives * theta_one_minus_theta)
        # Bottom
        denominator = input_delta + ((input_derivatives + input_derivatives_plus_one - 2 * input_delta)
                                     * theta_one_minus_theta)
        # The output
        outputs = input_cumheights + numerator / denominator

        # Top of the slope
        derivative_numerator = input_delta.pow(2) * (input_derivatives_plus_one * theta.pow(2)
                                                     + 2 * input_delta * theta_one_minus_theta
                                                     + input_derivatives * (1 - theta).pow(2))
        # How much it stretched
        logabsdet = torch.log(derivative_numerator) - 2 * torch.log(denominator)

        # Give results
        return outputs, logabsdet
