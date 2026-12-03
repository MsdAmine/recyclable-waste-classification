export const percent = (value: number) => `${(value * 100).toFixed(1)}%`
export const milliseconds = (value: number) => `${value.toFixed(1)} ms`
export const titleCase = (value: string) => value.charAt(0).toUpperCase() + value.slice(1)
export const duration = (seconds: number) => `${(seconds / 60).toFixed(1)} min`

export function validateImageFile(file: File): string | null {
  if (!['image/jpeg', 'image/png'].includes(file.type)) return 'Choose a JPEG or PNG image.'
  if (file.size === 0) return 'This image is empty. Choose another image.'
  if (file.size > 5 * 1024 * 1024) return 'Choose an image no larger than 5 MiB.'
  return null
}
